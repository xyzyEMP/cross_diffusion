"""Fixed five-shot DP transfer with optional generated-direction MMD."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import subprocess

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from datasets.paired_transfer_dataset import PairedTransferDataset
from engine.checkpoint import load_pretrained
from engine.direction_alignment import alignment_loss
from engine.prototype_inversion import joint_prototype_loss
from engine.training_utils import dp_loss, publish
from evaluation.metrics_navigation import aggregate


DEFAULT_INVERSION = dict(steps=20, lr=0.05, regularization=0.01, temperature=1., chunk_size=4)


class SPLSelection:
    def __init__(self, min_epochs=30, patience=8):
        self.min_epochs = min_epochs
        self.patience = patience
        self.best = None
        self.stale = 0

    def update(self, epoch, spl):
        if not math.isfinite(spl) or not 0 <= spl <= 1:
            raise ValueError("Validation SPL must be finite and in [0,1]")
        improved = self.best is None or spl > self.best["spl"]
        if improved:
            self.best = {"epoch": epoch, "spl": spl}
            self.stale = 0
        elif epoch >= self.min_epochs:
            self.stale += 1
        return improved, epoch >= self.min_epochs and self.stale >= self.patience


def record_source_snapshot(output, commit):
    root = Path(__file__).resolve().parents[1]
    source = {str(p.relative_to(root)): p.read_text()
              for folder in ("models", "engine", "datasets", "evaluation", "scripts", "utils", "configs")
              for p in (root / folder).rglob("*.py")}
    if commit is None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    publish({"commit": commit, "source_files": source}, output / "code_snapshot.json", is_json=True)
    return commit


def validate_navigation_rows(rows, records, seeds):
    expected = {(r["sample_id"], seed) for r in records for seed in seeds}
    observed = [(r["sample_id"], r["inference_seed"]) for r in rows]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Navigation validation did not return every task/seed")
    for row in rows:
        if not row["included_in_denominator"]:
            raise ValueError("Navigation validation contains an input failure")
        if not all(math.isfinite(row[key]) for key in ("spl", "success", "collision", "goal_progress")):
            raise ValueError("Non-finite navigation metric")


def strict_navigation_validate(model, config, records, seeds, navigation):
    from scripts.evaluate_transfer import evaluate_native

    rows, metrics = evaluate_native(model, config, records, navigation, seeds)
    validate_navigation_rows(rows, records, seeds)
    return rows, metrics


def restore_training_state(optimizer, checkpoint, method, max_epochs, learning_rate):
    epoch, updates = checkpoint["epoch"], checkpoint["target_updates"]
    if checkpoint["method"] != method:
        raise ValueError("Resume checkpoint method differs from --method")
    if type(epoch) is not int or not 0 <= epoch < max_epochs:
        raise ValueError("max-epochs must exceed the completed checkpoint epoch")
    if type(updates) is not int or updates < 0:
        raise ValueError("Resume checkpoint has invalid target_updates")
    optimizer.load_state_dict(checkpoint["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        group["initial_lr"] = learning_rate
    return epoch, updates


def sample_batch(dataset, sample_id, config, device):
    inputs, trajectory, mask = dataset.get_sample(sample_id)
    inputs = {key: value.unsqueeze(0).to(device) for key, value in inputs.items()}
    return config.observation_normalizer(inputs), trajectory.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)


def reviewed_prefix(batch, horizon):
    inputs, y, valid = batch
    return inputs, y, valid & (torch.arange(y.shape[1], device=y.device) < horizon)


def add_inversion_arguments(parser):
    group = parser.add_argument_group("Prototype pair inversion")
    group.add_argument("--inversion-steps", type=int, default=DEFAULT_INVERSION["steps"])
    group.add_argument("--latent-lr", type=float, default=DEFAULT_INVERSION["lr"])
    group.add_argument("--regularization", type=float, default=DEFAULT_INVERSION["regularization"])
    group.add_argument("--temperature", type=float, default=DEFAULT_INVERSION["temperature"])
    group.add_argument("--chunk-size", type=int, default=DEFAULT_INVERSION["chunk_size"])


def inversion_options(args):
    return dict(steps=args.inversion_steps, lr=args.latent_lr, regularization=args.regularization,
                temperature=args.temperature, chunk_size=args.chunk_size)


def transfer_step(model, config, dataset, pair, method, generator, *, num_samples=8,
                  bandwidth=1., alignment_weight=1., inversion=None, learn_pair_router=False,
                  joint_backbone=False):
    if method not in ("fft", "joint", "align"):
        raise ValueError(f"Unknown transfer method: {method}")
    device = next(model.parameters()).device
    dog_id = pair["dog_sample_id"]
    dog_inputs, target, target_mask = sample_batch(dataset, dog_id, config, device)
    if getattr(config, "planner", "dp") == "prototype_flow":
        if method == "joint":
            dog_horizon, car_horizon = pair["comparison_horizons"]
            car = sample_batch(dataset, pair["car_sample_id"], config, device)
            dog = (dog_inputs, target, target_mask)
            options = DEFAULT_INVERSION if inversion is None else inversion
            reviewed = (reviewed_prefix(car, car_horizon), reviewed_prefix(dog, dog_horizon))
            if learn_pair_router:
                pair_loss, dog_features, pair_weights = joint_prototype_loss(
                    model, *reviewed, generator=generator, return_routing=True, **options)
            else:
                pair_loss = joint_prototype_loss(model, *reviewed, generator=generator,
                                                 train_condition=joint_backbone, **options)
            replay_loss, car_features, car_weights = model.source_losses(*car)
            loss = pair_loss + replay_loss
            losses = {"pair_loss": pair_loss.detach().item(), "source_loss": replay_loss.detach().item()}
            if learn_pair_router:
                router_loss = model.router.episodic_loss(car_features, car_weights, dog_features, pair_weights)
                loss = loss + router_loss
                losses["router_loss"] = router_loss.detach().item()
            if not torch.isfinite(loss):
                raise ValueError("Prototype joint and replay loss must be finite")
            return loss, losses
        if method != "fft":
            raise ValueError("PrototypeFlow target training supports joint or fft")
        target_loss, scene_features, assignment_probs = model.source_losses(
            dog_inputs, target, target_mask
        )
        prior = model.router(scene_features, None)[0]
        prior_loss = -(assignment_probs.detach() * prior.clamp_min(
            torch.finfo(prior.dtype).tiny
        ).log()).sum(-1).mean()
        loss = target_loss + prior_loss
        if not torch.isfinite(loss):
            raise ValueError("PrototypeFlow FFT loss is not finite")
        return loss, {"target_loss": float(target_loss.detach()), "prior_loss": float(prior_loss.detach())}
    else:
        target_loss = dp_loss(model, config, dog_inputs, target, target_mask)
        source_loss = target_loss.new_zeros(())
    mmd = target_loss.new_zeros(())
    if method in ("joint", "align"):
        car_id = pair["car_sample_id"]
        car_inputs, source, source_mask = sample_batch(dataset, car_id, config, device)
        source_loss = dp_loss(model, config, car_inputs, source, source_mask)
    if method == "align":
        horizons = pair["comparison_horizons"]
        mmd = alignment_loss(
            model, dog_inputs, car_inputs,
            torch.tensor([horizons[0]], device=device), torch.tensor([horizons[1]], device=device),
            dataset.frame_yaw(dog_id).reshape(1).to(device),
            dataset.frame_yaw(car_id).reshape(1).to(device),
            num_samples=num_samples, bandwidth=bandwidth, generator=generator,
        )
    loss = target_loss + source_loss + alignment_weight * mmd
    if not torch.isfinite(loss):
        raise ValueError("Transfer loss is not finite")
    return loss, {"target_loss": float(target_loss.detach()),
                  "source_loss": float(source_loss.detach()), "mmd": float(mmd.detach())}


class DistributedTransferLoss(torch.nn.Module):
    def __init__(self, model, config, dataset, method, generator, world_size):
        super().__init__()
        self.model = model
        self.config = config
        self.dataset = dataset
        self.method = method
        self.generator = generator
        self.world_size = world_size

    def forward(self, pair, batch_size):
        if pair is None:
            # Empty ranks synchronize zero gradients without repeating a support sample.
            return sum(p.reshape(-1)[0] * 0 for p in self.model.parameters() if p.requires_grad), {}
        loss, losses = transfer_step(self.model, self.config, self.dataset, pair, self.method, self.generator)
        return loss * self.world_size / batch_size, losses


def main():
    from models.diffusion.planner import Diffusion_Planner
    from models.diffusion.prototype_flow import PrototypeFlowPlanner
    from scripts.evaluate_transfer import load_native_tasks, validate_native_map
    from evaluation.native_navigation import NavigationMap
    from utils.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("fft", "joint", "align"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--cache", help="Prepared DP input cache with original sample IDs")
    inputs.add_argument("--dog-cache-dir", help="Directory containing the five frozen dog corridor NPZs")
    parser.add_argument("--pairs", help="Original reviewed pairs.jsonl for --cache")
    parser.add_argument("--args", required=True, help="DP args.json including its normalizers")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-weights", choices=("model", "ema_state_dict"), required=True)
    parser.add_argument("--sampling-mode", choices=("legacy", "dpm", "direct"),
                        help="DP sampling for navigation validation and test; saved with model args")
    parser.add_argument("--prototype-from-dp", action="store_true",
                        help="Initialize prototype flow directly from original DP EMA and fit it on the reviewed pairs")
    parser.add_argument("--joint-backbone", action="store_true",
                        help="Fit the bank, scene encoder and DiT (including route encoder) in pretrained flow joint")
    parser.add_argument("--resume", action="store_true", help="Restore AdamW and completed epochs from --checkpoint")
    parser.add_argument("--val-navigation-manifest", required=True)
    parser.add_argument("--scenario-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--code-commit", help="Source checkout commit when deploying without Git metadata")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--navigation-every-epochs", type=int, default=5)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--mmd-bandwidth", type=float, default=1.)
    parser.add_argument("--alignment-weight", type=float, default=1.)
    add_inversion_arguments(parser)
    args = parser.parse_args()
    input_args = json.loads(Path(args.args).read_text())
    model_args = input_args
    if args.prototype_from_dp:
        if (args.method != "joint" or args.resume or args.checkpoint_weights != "ema_state_dict"
                or input_args.get("planner", "dp") != "dp" or input_args.get("diffusion_model_type") != "x_start"):
            parser.error("--prototype-from-dp requires original x_start DP args, joint, and ema_state_dict")
        model_args = {**input_args, "planner": "prototype_flow", "diffusion_model_type": "velocity",
                      "prototype_count": 32, "prototype_dim": 16, "prototype_sigma": 0.1, "flow_steps": 10}
    planner = model_args.get("planner", "dp")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    primary = rank == 0
    if world_size > 1:
        if planner != "dp" or args.method not in ("fft", "joint") or args.resume:
            parser.error("DDP transfer supports fresh DP FFT/joint training only")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=timedelta(hours=4))
    if args.sampling_mode is not None:
        if planner != "dp" or args.method not in ("fft", "joint"):
            parser.error("--sampling-mode requires DP FFT or joint")
        if args.resume and args.sampling_mode != input_args.get("dp_sampling_mode", "legacy"):
            parser.error("Resuming training requires the checkpoint's sampling mode")
        model_args = {**model_args, "dp_sampling_mode": args.sampling_mode}
    if args.dog_cache_dir is not None:
        if planner != "prototype_flow" or args.method != "fft" or args.pairs is not None:
            parser.error("--dog-cache-dir requires prototype flow FFT without --pairs")
    elif args.pairs is None:
        parser.error("--cache requires --pairs")
    if args.joint_backbone and (planner != "prototype_flow" or args.method != "joint" or args.prototype_from_dp):
        parser.error("--joint-backbone requires joint transfer from a pretrained prototype flow")
    if args.max_epochs is None:
        args.max_epochs = 100 if planner == "prototype_flow" else 500
    if args.resume and args.checkpoint_weights != "model":
        parser.error("Resuming training requires --checkpoint-weights model")
    if (not math.isfinite(args.learning_rate) or not math.isfinite(args.min_learning_rate)
            or not 0 < args.min_learning_rate <= args.learning_rate):
        parser.error("Require finite 0 < min-learning-rate <= learning-rate")
    if not 1 <= args.min_epochs <= args.max_epochs:
        parser.error("Require 1 <= min-epochs <= max-epochs")
    if not 1 <= args.navigation_every_epochs <= args.max_epochs or args.early_stop_patience < 1:
        parser.error("Invalid navigation frequency or patience")
    if args.num_samples < 2 or not math.isfinite(args.mmd_bandwidth) or args.mmd_bandwidth <= 0:
        parser.error("Require num-samples >= 2 and finite positive bandwidth")
    if not math.isfinite(args.alignment_weight) or args.alignment_weight < 0:
        parser.error("alignment-weight must be finite and nonnegative")
    if planner == "dp":
        if model_args.get("diffusion_model_type") != "x_start":
            raise ValueError("--args must describe the pretrained DP x_start model")
    elif planner == "prototype_flow":
        if args.method not in ("joint", "fft") or (not args.prototype_from_dp and args.checkpoint_weights != "model"):
            parser.error("PrototypeFlow requires --method joint or fft and --checkpoint-weights model")
    else:
        raise ValueError(f"Unsupported transfer planner: {planner}")
    config = Config(args.args, None)
    if args.sampling_mode is not None:
        config.dp_sampling_mode = args.sampling_mode
    if args.prototype_from_dp:
        for key in ("planner", "diffusion_model_type", "prototype_count", "prototype_dim", "prototype_sigma", "flow_steps"):
            setattr(config, key, model_args[key])
    config.device = "cuda"
    if args.dog_cache_dir is not None:
        from datasets.head_tartan_transfer import FiveShotDogDataset
        dataset = FiveShotDogDataset(args.dog_cache_dir, config)
        reviewed_pairs = ()
    else:
        dataset = PairedTransferDataset(args.cache, args.pairs, config)
        reviewed_pairs = dataset.pairs
    records = load_native_tasks(args.val_navigation_manifest, args.scenario_root, "val")
    navigation = NavigationMap(args.map_root)
    validate_native_map(navigation)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    initialization = {}
    if args.prototype_from_dp:
        from engine.training_utils import initialize_prototype_from_dp
        dp_model = Diffusion_Planner(Config(args.args, None))
        checkpoint = load_pretrained(dp_model, args.checkpoint, "ema_state_dict", input_args)
        model = PrototypeFlowPlanner(config)
        initialization = initialize_prototype_from_dp(model, dp_model)
        del dp_model
    else:
        model = PrototypeFlowPlanner(config) if planner == "prototype_flow" else Diffusion_Planner(config)
        checkpoint = load_pretrained(model, args.checkpoint, args.checkpoint_weights, input_args)
    if planner == "prototype_flow" and "support_memory" in checkpoint:
        raise ValueError("Prototype transfer requires weights before final support memory construction")
    center_training = planner == "prototype_flow" and args.method == "joint"
    direct_training = center_training and (
        args.prototype_from_dp or (args.resume and checkpoint.get("prototype_training_init") == "direct_dp_ema"))
    if args.resume and args.joint_backbone != checkpoint.get("joint_backbone", False):
        parser.error("Resume requires the same --joint-backbone setting as the checkpoint")
    if args.joint_backbone and direct_training:
        parser.error("--joint-backbone cannot resume direct DP initialization")
    previous_center_updates = checkpoint.get("prototype_center_updates", 0)
    model.cuda().requires_grad_(not center_training)
    if center_training:
        model.bank.centers.requires_grad_(True)
    if args.joint_backbone:
        model.bank.requires_grad_(True)
        model.encoder.requires_grad_(True)
        model.decoder.decoder.dit.requires_grad_(True)
    if direct_training:
        model.bank.requires_grad_(True)
        model.router.requires_grad_(True)
        model.decoder.decoder.dit.final_layer.proj[-1].requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=1e-4)
    start_epoch, updates = 0, 0
    baseline_path = None
    if args.resume:
        if checkpoint.get("world_size", 1) != world_size:
            parser.error("Resuming training requires the original world size")
        start_epoch, updates = restore_training_state(
            optimizer, checkpoint, args.method, args.max_epochs, args.learning_rate)
        baseline_path = Path(args.checkpoint).parent / f"validation_epoch_{start_epoch}.json"
        baseline_rows = json.loads(baseline_path.read_text())
        validate_navigation_rows(baseline_rows, records, [11, 23, 47])
    start_updates = updates
    del checkpoint
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.max_epochs - start_epoch, eta_min=args.min_learning_rate)
    pair_rng = random.Random(args.seed)
    sampling_rng = torch.Generator(device="cuda").manual_seed(args.seed + rank)
    training_loss = None
    if world_size > 1:
        training_loss = DistributedDataParallel(
            DistributedTransferLoss(model, config, dataset, args.method, sampling_rng, world_size),
            device_ids=[torch.cuda.current_device()], broadcast_buffers=False, find_unused_parameters=True)
    inversion = inversion_options(args) if center_training else None
    selection = SPLSelection(args.min_epochs, args.early_stop_patience)
    output = Path(args.output)
    if primary:
        output.mkdir(parents=True, exist_ok=False)
        publish(model_args, output / "model_args.json", is_json=True)
        record_source_snapshot(output, args.code_commit)
        publish({**vars(args), "support_ids": list(dataset.support_ids), "reviewed_pairs": len(reviewed_pairs),
                 "sampling_mode": model_args.get("dp_sampling_mode", "legacy") if planner == "dp" else None,
                 "source_samples": len({p['car_sample_id'] for p in reviewed_pairs}),
                 "validation_tasks": len(records), "precision": "fp32", "inference_seeds": [11, 23, 47],
                 "world_size": world_size, "global_dog_batch": world_size,
                 "updates_per_epoch": math.ceil(len(dataset.support_ids) / world_size),
                 "rank_seed_rule": "seed + rank", "pair_order_seed": args.seed,
                 "start_epoch": start_epoch, "start_updates": updates,
                 "resume_validation": str(baseline_path) if baseline_path is not None else None,
                 "random_state_initialization": "reset_from_seed",
                 **initialization,
                 **({"trainable_parameters": [n for n, p in model.named_parameters() if p.requires_grad]}
                    if center_training else {})},
                output / "run.json", is_json=True)
    if world_size > 1:
        dist.barrier()
    history, navigation_history, pair_history = [], [], []
    if args.resume:
        metrics = aggregate(baseline_rows)
        selection.update(start_epoch, float(metrics["spl"]))
        navigation_history.append({"epoch": start_epoch, "target_updates": updates, **metrics})
        publish({"epoch": start_epoch, "metrics": metrics, "validation_source": str(baseline_path)},
                output / "resume_validation.json", is_json=True)
        publish({"model": model.state_dict(), "model_args": model_args, "epoch": start_epoch,
                 "target_updates": updates, "method": args.method, "navigation_metrics": metrics,
                 **({"prototype_center_updates": previous_center_updates} if planner == "prototype_flow" else {}),
                 **({"prototype_training_init": "direct_dp_ema"} if direct_training else {}),
                 **({"joint_backbone": True} if args.joint_backbone else {}),
                 "selection": "highest_target_task_spl_then_earliest_epoch"},
                output / "navigation_best.pt")
    else:
        if direct_training:
            publish({"status": "epoch0_navigation", "epoch": 0, "target_updates": 0,
                     "validation_tasks": len(records), "inference_seeds": [11, 23, 47]},
                    output / "metrics.json", is_json=True)
        rows, metrics = strict_navigation_validate(model, config, records, [11, 23, 47], navigation)
        if primary:
            publish({"epoch": 0, "metrics": metrics, "rollouts": rows}, output / "zero_shot.json", is_json=True)
    stop_reason = "max_epochs"
    for epoch in range(start_epoch + 1, args.max_epochs + 1):
        model.train(not center_training)
        epoch_pairs = list(dataset.sample_epoch(pair_rng))
        for start in range(0, len(epoch_pairs), world_size):
            batch = epoch_pairs[start:start + world_size]
            pair = batch[rank] if rank < len(batch) else None
            optimizer.zero_grad(set_to_none=True)
            if training_loss is None:
                loss, losses = transfer_step(model, config, dataset, pair, args.method, sampling_rng,
                                             num_samples=args.num_samples, bandwidth=args.mmd_bandwidth,
                                             alignment_weight=args.alignment_weight, inversion=inversion,
                                             learn_pair_router=direct_training, joint_backbone=args.joint_backbone)
            else:
                loss, losses = training_loss(pair, len(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            batch_losses = [None] * world_size
            if world_size > 1:
                dist.all_gather_object(batch_losses, losses)
            else:
                batch_losses[0] = losses
            if primary:
                for item, item_losses in zip(batch, batch_losses):
                    history.append({"epoch": epoch, "update": updates, "sample_id": item["dog_sample_id"],
                                    "lr": optimizer.param_groups[0]["lr"], **item_losses})
                    if args.dog_cache_dir is None:
                        pair_history.append(item["record_id"])
            if direct_training and updates == 1:
                print(json.dumps({"epoch": epoch, "target_updates": updates, **losses}), flush=True)
        scheduler.step()
        prototype_metadata = {}
        if planner == "prototype_flow":
            prototype_metadata["prototype_center_updates"] = previous_center_updates + (
                updates - start_updates if center_training else 0)
        if direct_training:
            prototype_metadata["prototype_training_init"] = "direct_dp_ema"
        if args.joint_backbone:
            prototype_metadata["joint_backbone"] = True
        checkpoint = {"model": model.state_dict(), "model_args": model_args,
                      "epoch": epoch, "target_updates": updates, "method": args.method,
                      "world_size": world_size,
                      "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), **prototype_metadata}
        if primary:
            publish(checkpoint, output / "last.pt")
        if epoch % args.navigation_every_epochs == 0:
            rows, metrics = strict_navigation_validate(model, config, records, [11, 23, 47], navigation)
            improved, stop = selection.update(epoch, float(metrics["spl"]))
            navigation_history.append({"epoch": epoch, "target_updates": updates, **metrics})
            if primary:
                publish(rows, output / f"validation_epoch_{epoch}.json", is_json=True)
            if improved and primary:
                publish({"model": model.state_dict(), "model_args": model_args, "epoch": epoch,
                         "world_size": world_size,
                         "target_updates": updates, "method": args.method, "navigation_metrics": metrics,
                         **prototype_metadata,
                         "selection": "highest_target_task_spl_then_earliest_epoch"},
                        output / "navigation_best.pt")
            if stop and not args.no_early_stop:
                stop_reason = "navigation_patience"
        if primary:
            publish({"method": args.method, "epoch": epoch, "target_updates": updates,
                     "best": selection.best, "stale_navigation_checks": selection.stale,
                     "loss_history": history, "navigation_history": navigation_history,
                     "sampled_pair_ids": pair_history, "stop_reason": stop_reason},
                    output / "metrics.json", is_json=True)
            print(json.dumps({"epoch": epoch, "updates": updates, "best": selection.best}), flush=True)
        if stop_reason == "navigation_patience":
            break
    if primary:
        result = json.loads((output / "metrics.json").read_text())
        result["status"] = "complete"
        publish(result, output / "metrics.json", is_json=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
