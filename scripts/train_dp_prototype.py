"""Train paired noise templates or routing, optionally adapting the DP."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from datasets.paired_transfer_dataset import PairedTransferDataset
from engine.checkpoint import load_pretrained
from engine.dp_prototype_training import combine_pair_errors, pair_errors, PairedTrainingLoss
from engine.training_utils import publish
from models.diffusion.dp_prototype import DPPrototypePlanner
from models.diffusion.planner import Diffusion_Planner
from scripts.train_transfer import (
    SPLSelection, record_source_snapshot, reviewed_prefix, sample_batch, strict_navigation_validate,
)
from utils.config import Config


def replay_training_rng(dataset, config, order_rng, noise_rng, epochs, source):
    """Recover the two training streams from the saved, complete epoch orders."""
    for epoch in range(1, epochs + 1):
        dogs = list(dataset.support_ids)
        order_rng.shuffle(dogs)
        pair_ids = []
        for dog_id in dogs:
            pairs = list(dataset.pairs_by_target[dog_id])
            order_rng.shuffle(pairs)
            for pair in pairs:
                pair_ids.append(pair["record_id"])
                for _ in range(2):
                    torch.randn((1, config.predicted_neighbor_num, config.future_len, 4),
                                device=noise_rng.device, generator=noise_rng)
        rows = json.loads((source / f"pairs_epoch_{epoch}.json").read_text())
        if pair_ids != [row["record_id"] for row in rows]:
            raise ValueError(f"Resume pair order differs from saved epoch {epoch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("templates", "router"), required=True)
    parser.add_argument("--args", required=True)
    parser.add_argument("--checkpoint", required=True, help="Official DP checkpoint, ema_state_dict")
    parser.add_argument("--template-checkpoint", help="Initial or learned templates for router training")
    parser.add_argument("--train-dp", action="store_true", help="Allow DP gradients through each stage's original loss")
    parser.add_argument("--sampling-mode", choices=("dpm", "direct", "legacy"), default="dpm",
                        help="dpm: 10 calls without terminal denoising; direct: one x_start call; legacy: 10+1 calls")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume-from", help="Prior stage output; resume its last complete training epoch")
    parser.add_argument("--resume-path-map", help="JSON mapping original input paths to verified shared copies")
    parser.add_argument("--code-commit")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--prototype-count", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--pair-error-reduction", choices=("mean", "max"), default="mean")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--val-navigation-manifest")
    parser.add_argument("--scenario-root")
    parser.add_argument("--map-root")
    parser.add_argument("--navigation-every-epochs", type=int, default=5)
    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    args = parser.parse_args()
    if (args.epochs < 1 or args.chunk_size < 1 or args.prototype_count < 1
            or not math.isfinite(args.temperature) or args.temperature <= 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Require positive epochs, chunk size, prototype count, temperature and learning rate")
    if args.stage == "router":
        if not all((args.template_checkpoint, args.val_navigation_manifest, args.scenario_root, args.map_root)):
            parser.error("Router training requires templates and navigation validation inputs")
        if not 1 <= args.min_epochs <= args.epochs or args.navigation_every_epochs < 1 or args.early_stop_patience < 1:
            parser.error("Invalid navigation selection settings")
    elif args.template_checkpoint:
        parser.error("Template training starts from the official DP and freshly initialized templates")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=timedelta(hours=4))
    primary = rank == 0
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    input_args = json.loads(Path(args.args).read_text())
    config = Config(args.args, None)
    if config.planner != "dp" or config.diffusion_model_type != "x_start":
        parser.error("Initialization must be the original DP x_start configuration")
    config.device = "cuda"
    dp = Diffusion_Planner(config)
    load_pretrained(dp, args.checkpoint, "ema_state_dict", input_args)
    reference = {key: value.detach().cpu().clone() for key, value in dp.state_dict().items()}
    model_args = {**input_args, "planner": "dp_prototype", "prototype_count": args.prototype_count}
    if args.sampling_mode != "legacy" or "dp_sampling_mode" in input_args:
        model_args["dp_sampling_mode"] = args.sampling_mode
    config.planner = "dp_prototype"
    config.prototype_count = args.prototype_count
    config.dp_sampling_mode = args.sampling_mode
    model = DPPrototypePlanner(config)
    model.encoder.load_state_dict(dp.encoder.state_dict(), strict=True)
    model.decoder.load_state_dict(dp.decoder.state_dict(), strict=True)
    del dp
    if args.template_checkpoint:
        source = load_pretrained(model, args.template_checkpoint, "model", model_args)
        if source.get("stage") != "templates":
            parser.error("Router initialization requires a template-stage checkpoint")
        if source.get("train_dp", False) != args.train_dp:
            parser.error("Template checkpoint and router stage must use the same DP training policy")
        if source.get("pair_error_reduction", "mean") != args.pair_error_reduction:
            parser.error("Template checkpoint and router stage must use the same pair error reduction")
    model.cuda().eval().requires_grad_(args.train_dp)
    if args.stage == "templates":
        model.noise_templates.requires_grad_(True)
    else:
        model.router.requires_grad_(True)
    if args.train_dp:
        reference = {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if (args.stage == "templates" and key.startswith("router."))
            or (args.stage == "router" and (
                key == "noise_templates" or (key.startswith("decoder.")
                and not key.startswith("decoder.decoder.dit.route_encoder."))))
        }
    elif args.stage == "router":
        reference["noise_templates"] = model.noise_templates.detach().cpu().clone()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)
    dataset = PairedTransferDataset(args.cache, args.pairs, config)
    expected_pair_ids = {pair["record_id"] for pair in dataset.pairs}
    order_rng = random.Random(args.seed)
    noise_rng = torch.Generator(device="cuda").manual_seed(args.seed)
    resume = Path(args.resume_from) if args.resume_from else None
    resume_epoch = 0
    updates = 0
    previous_metrics = None
    if resume:
        relocated_paths = {}
        if args.resume_path_map:
            for row in json.loads(Path(args.resume_path_map).read_text())["mappings"]:
                if row["copied"] is not True:
                    raise ValueError(f"Resume input copy is unverified: {row['old_path']}")
                relocated_paths[row["old_path"]] = row["new_path"]
        previous_run = json.loads((resume / "run.json").read_text())
        for key, value in vars(args).items():
            previous_value = previous_run.get(key, "mean" if key == "pair_error_reduction" else None)
            if key == "sampling_mode":
                previous_value = previous_run.get(key, "legacy")
            if key in ("args", "checkpoint", "template_checkpoint", "cache", "pairs",
                       "val_navigation_manifest", "scenario_root", "map_root"):
                previous_value = relocated_paths.get(previous_value, previous_value)
            if key not in ("output", "resume_from", "resume_path_map", "code_commit") and previous_value != value:
                raise ValueError(f"Resume argument differs from original run: {key}")
        if previous_run["support_ids"] != list(dataset.support_ids):
            raise ValueError("Resume support order differs from original run")
        source = load_pretrained(model, resume / "last.pt", "model", model_args)
        if (source["stage"] != args.stage or source["train_dp"] != args.train_dp
                or source.get("pair_error_reduction", "mean") != args.pair_error_reduction):
            raise ValueError("Resume checkpoint training policy differs from the requested stage")
        resume_epoch, updates = source["epoch"], source["updates"]
        prior_start_epoch = previous_run.get("resume_epoch", 0)
        prior_start_updates = previous_run.get("resume_updates", 0)
        expected_updates = (prior_start_updates + (resume_epoch - prior_start_epoch)
                            * previous_run["updates_per_epoch"])
        if not 1 <= resume_epoch <= args.epochs or updates != expected_updates:
            raise ValueError("Resume checkpoint is not a complete training epoch")
        optimizer.load_state_dict(source["optimizer"])
        previous_metrics = json.loads((resume / "metrics.json").read_text())
        if previous_metrics["status"] == "complete":
            raise ValueError("Requested stage is already complete")
        if previous_metrics["epoch"] not in (resume_epoch - 1, resume_epoch):
            raise ValueError("Resume metrics and checkpoint epochs are inconsistent")
        replay_training_rng(dataset, config, order_rng, noise_rng, resume_epoch, resume)
    training_loss = PairedTrainingLoss(model, args.stage, train_features=args.train_dp,
                                      pair_error_reduction=args.pair_error_reduction)
    if world_size > 1:
        training_loss = DistributedDataParallel(training_loss, device_ids=[torch.cuda.current_device()],
                                                broadcast_buffers=False, find_unused_parameters=True)
    output = Path(args.output)
    if primary:
        output.mkdir(parents=True, exist_ok=False)
        publish(model_args, output / "model_args.json", is_json=True)
        record_source_snapshot(output, args.code_commit)
        publish({**vars(args), "support_ids": list(dataset.support_ids), "reviewed_pairs": len(dataset.pairs),
                 "source_samples": len({p["car_sample_id"] for p in dataset.pairs}),
                 "precision": "fp32", "initialization_weights": "ema_state_dict",
                 "model_mode": "eval", "updates_per_epoch": math.ceil(len(dataset.support_ids) / world_size),
                 "world_size": world_size, "global_dog_batch": world_size,
                 "resume_epoch": resume_epoch, "resume_updates": updates,
                 "trainable_parameters": [name for name, p in model.named_parameters() if p.requires_grad]},
                output / "run.json", is_json=True)
    if world_size > 1:
        dist.barrier()

    def verify_unchanged():
        state = model.state_dict()
        for key, value in reference.items():
            if not torch.equal(state[key].detach().cpu(), value):
                raise ValueError(f"Parameter outside the stage's update path changed: {key}")

    def checkpoint(epoch, updates):
        return {"model": model.state_dict(), "model_args": model_args,
                "stage": args.stage, "train_dp": args.train_dp, "epoch": epoch, "updates": updates,
                "pair_error_reduction": args.pair_error_reduction,
                "initialization_checkpoint": args.checkpoint, "template_checkpoint": args.template_checkpoint}

    verify_unchanged()
    if resume and primary:
        for name in ("initial.pt", "last.pt"):
            shutil.copy2(resume / name, output / name)
        for epoch in range(1, resume_epoch + 1):
            shutil.copy2(resume / f"pairs_epoch_{epoch}.json", output / f"pairs_epoch_{epoch}.json")
    elif primary:
        publish(checkpoint(0, 0), output / "initial.pt")
    selection = SPLSelection(args.min_epochs, args.early_stop_patience)
    navigation_history = []
    stop_reason = "max_epochs"
    if resume:
        navigation_history = previous_metrics["navigation_history"]
        expected_epochs = (list(range(args.navigation_every_epochs, previous_metrics["epoch"] + 1,
                                      args.navigation_every_epochs)) if args.stage == "router" else [])
        if [row["epoch"] for row in navigation_history] != expected_epochs:
            raise ValueError("Resume navigation history is incomplete")
        for row in navigation_history:
            _, stop = selection.update(row["epoch"], float(row["spl"]))
            if stop:
                stop_reason = "navigation_patience"
            if primary:
                shutil.copy2(resume / f"validation_epoch_{row['epoch']}.json",
                             output / f"validation_epoch_{row['epoch']}.json")
        if selection.best != previous_metrics["best"]:
            raise ValueError("Resume navigation selection differs from saved metrics")
        if selection.best is not None:
            best = torch.load(resume / "navigation_best.pt", map_location="cpu")
            if best["epoch"] != selection.best["epoch"]:
                raise ValueError("Resume best checkpoint differs from navigation history")
            if primary:
                shutil.copy2(resume / "navigation_best.pt", output / "navigation_best.pt")
        metrics = previous_metrics
        if primary:
            publish(metrics, output / "metrics.json", is_json=True)
    if args.stage == "router" and primary:
        from evaluation.native_navigation import NavigationMap
        from scripts.evaluate_transfer import load_native_tasks, validate_native_map
        records = load_native_tasks(args.val_navigation_manifest, args.scenario_root, "val")
        navigation = NavigationMap(args.map_root)
        validate_native_map(navigation)
        if resume:
            shutil.copy2(resume / "zero_shot.json", output / "zero_shot.json")
        else:
            publish({"status": "epoch0_navigation", "epoch": 0, "updates": 0},
                    output / "metrics.json", is_json=True)
            rows, metrics = strict_navigation_validate(model, config, records, [11, 23, 47], navigation)
            publish({"epoch": 0, "metrics": metrics, "rollouts": rows}, output / "zero_shot.json", is_json=True)
    if world_size > 1:
        dist.barrier()

    pending_epoch = resume_epoch if resume and previous_metrics["epoch"] < resume_epoch else None
    first_epoch = pending_epoch if pending_epoch is not None else resume_epoch + 1
    epoch = resume_epoch
    for epoch in range(first_epoch, args.epochs + 1) if stop_reason != "navigation_patience" else ():
        model.eval()
        dogs = [] if epoch == pending_epoch else list(dataset.support_ids)
        if epoch != pending_epoch:
            order_rng.shuffle(dogs)
        pair_rows = []
        weighted_loss = 0.
        usage = torch.zeros(args.prototype_count, device="cuda")
        if epoch == pending_epoch:
            pair_rows = json.loads((resume / f"pairs_epoch_{epoch}.json").read_text())
        epoch_batches = []
        for dog_id in dogs:
            pairs = list(dataset.pairs_by_target[dog_id])
            order_rng.shuffle(pairs)
            pair_noises = [tuple(torch.randn(
                (1, config.predicted_neighbor_num, config.future_len, 4),
                device="cuda", generator=noise_rng) * 0.5 for _ in range(2)) for pair in pairs]
            epoch_batches.append((dog_id, pairs, pair_noises))
        for start in range(0, len(epoch_batches), world_size):
            group = epoch_batches[start:start + world_size]
            active = rank < len(group)
            dog_id, pairs, pair_noises = group[rank if active else 0]
            local_rows = []
            optimizer.zero_grad(set_to_none=True)
            for pair_index, (pair, noises) in enumerate(zip(pairs, pair_noises)):
                dog_horizon, car_horizon = pair["comparison_horizons"]
                car = reviewed_prefix(sample_batch(dataset, pair["car_sample_id"], config, "cuda"), car_horizon)
                dog = reviewed_prefix(sample_batch(dataset, dog_id, config, "cuda"), dog_horizon)
                car_error, dog_error = pair_errors(model, car, dog, noises, args.chunk_size)
                joint_error = combine_pair_errors(car_error, dog_error, args.pair_error_reduction)
                posterior = (-joint_error / args.temperature).softmax(0).detach()
                reconstruction = (posterior * joint_error).sum().item()
                row = {"record_id": pair["record_id"], "dog_sample_id": dog_id,
                       "car_sample_id": pair["car_sample_id"], "pair_reconstruction": reconstruction,
                       "car_reconstruction": (posterior * car_error).sum().item(),
                       "dog_reconstruction": (posterior * dog_error).sum().item(),
                       "pair_mean_reconstruction": (posterior * (car_error + dog_error) / 2).sum().item(),
                       "pair_max_reconstruction": (posterior * torch.maximum(car_error, dog_error)).sum().item(),
                       "posterior": posterior.cpu().tolist()}
                chunks = (list(range(0, args.prototype_count, args.chunk_size))
                          if args.stage == "templates" else [None])
                for chunk_index, chunk_start in enumerate(chunks):
                    final_microstep = pair_index == len(pairs) - 1 and chunk_index == len(chunks) - 1
                    context = (training_loss.no_sync() if world_size > 1 and not final_microstep
                               else nullcontext())
                    ids = (torch.arange(chunk_start, min(chunk_start + args.chunk_size, args.prototype_count),
                                        device="cuda") if chunk_start is not None else None)
                    with context:
                        loss, agreement = training_loss(car, dog, noises, posterior, ids)
                        scale = world_size / len(group) if active else 0.
                        (loss * scale / len(pairs)).backward()
                    if args.stage == "router":
                        row.update(router_loss=loss.detach().item(), top1_agreement=agreement)
                if active:
                    local_rows.append(row)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            gathered = [None] * world_size
            if world_size > 1:
                dist.all_gather_object(gathered, local_rows)
            else:
                gathered[0] = local_rows
            pair_rows.extend(row for rank_rows in gathered for row in rank_rows)
            if primary:
                publish({"status": "training", "stage": args.stage, "epoch": epoch,
                         "updates": updates, "pairs_completed_this_epoch": len(pair_rows),
                         "last_dog": group[-1][0], "gradient_norm": float(grad_norm)},
                        output / "progress.json", is_json=True)
                print(json.dumps({"epoch": epoch, "updates": updates, "dogs": [item[0] for item in group],
                                  "pairs_completed": len(pair_rows), "gradient_norm": float(grad_norm)}), flush=True)
        pair_ids = [row["record_id"] for row in pair_rows]
        if len(pair_ids) != len(expected_pair_ids) or set(pair_ids) != expected_pair_ids:
            raise ValueError("Each epoch must visit every reviewed pair exactly once")
        for row in pair_rows:
            pair_count = len(dataset.pairs_by_target[row["dog_sample_id"]])
            loss_key = "pair_reconstruction" if args.stage == "templates" else "router_loss"
            weighted_loss += row[loss_key] / pair_count / len(dataset.support_ids)
            usage += torch.tensor(row["posterior"], device="cuda") / pair_count / len(dataset.support_ids)
        verify_unchanged()
        if primary:
            saved = checkpoint(epoch, updates)
            saved["optimizer"] = optimizer.state_dict()
            publish(saved, output / "last.pt")
            publish(pair_rows, output / f"pairs_epoch_{epoch}.json", is_json=True)
        if args.stage == "router" and epoch % args.navigation_every_epochs == 0:
            metrics = None
            if primary:
                publish({"status": "navigation", "stage": args.stage, "epoch": epoch, "updates": updates},
                        output / "progress.json", is_json=True)
                rows, metrics = strict_navigation_validate(model, config, records, [11, 23, 47], navigation)
                publish(rows, output / f"validation_epoch_{epoch}.json", is_json=True)
            if world_size > 1:
                shared = [metrics]
                dist.broadcast_object_list(shared, src=0)
                metrics = shared[0]
            improved, stop = selection.update(epoch, float(metrics["spl"]))
            navigation_history.append({"epoch": epoch, "updates": updates, **metrics})
            if improved and primary:
                best = checkpoint(epoch, updates)
                best.update(navigation_metrics=metrics, selection="highest_spl_then_earliest_epoch")
                publish(best, output / "navigation_best.pt")
            if stop:
                stop_reason = "navigation_patience"
        centers = model.noise_templates.detach()
        metrics = {"status": "running", "stage": args.stage, "epoch": epoch, "updates": updates,
                   "pairs_this_epoch": len(pair_rows), "weighted_loss": weighted_loss,
                   "best": selection.best, "navigation_history": navigation_history,
                   "prototype_usage": usage.cpu().tolist(),
                   "template_std": centers.std().item(),
                   "mean_template_distance": torch.pdist(centers.flatten(1)).mean().item(),
                   "frozen_dp_verified": not args.train_dp, "unchanged_parameters_verified": True,
                   "train_dp": args.train_dp, "stop_reason": stop_reason}
        if primary:
            publish(metrics, output / "metrics.json", is_json=True)
            print(json.dumps({key: metrics[key] for key in ("epoch", "updates", "weighted_loss", "best")}), flush=True)
        if stop_reason == "navigation_patience":
            break
    verify_unchanged()
    metrics["status"] = "complete"
    if primary:
        publish(checkpoint(epoch, updates), output / "final.pt")
        publish(metrics, output / "metrics.json", is_json=True)
        publish({"status": "complete", "stage": args.stage, "epoch": epoch, "updates": updates},
                output / "progress.json", is_json=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
