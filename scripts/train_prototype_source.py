"""Train prototype flow and router from source-only DP-format cache episodes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

import torch
from torch.utils.data import DataLoader

from datasets.nuplan_prototype import NuPlanPrototypeDataset, full_source_batches
from datasets.paired_transfer_dataset import INPUT_KEYS
from engine.training_utils import initialize_prototype_from_dp, publish
from scripts.train_transfer import load_pretrained, record_source_snapshot


def load_source_cache(path):
    cache = torch.load(path, map_location="cpu")
    required = {"sample_ids", "inputs", "trajectory", "valid_mask"}
    if not isinstance(cache, dict) or not required.issubset(cache):
        raise ValueError(f"Source cache must contain {sorted(required)}")
    sample_ids = cache["sample_ids"]
    if (not isinstance(sample_ids, list) or not all(isinstance(x, str) and x for x in sample_ids)
            or len(set(sample_ids)) != len(sample_ids)):
        raise ValueError("Source cache sample_ids must be unique nonempty strings")
    source_ids = [sample_id for sample_id in sample_ids if sample_id.startswith("car_")]
    if not source_ids:
        raise ValueError("Source cache contains no car_ source samples")
    count = len(sample_ids)
    inputs = cache["inputs"]
    if not isinstance(inputs, dict) or not INPUT_KEYS.issubset(inputs):
        missing = INPUT_KEYS - set(inputs) if isinstance(inputs, dict) else INPUT_KEYS
        raise ValueError(f"Source cache inputs are missing fields: {sorted(missing)}")
    for key in INPUT_KEYS:
        value = inputs[key]
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] != count:
            raise ValueError(f"Source cache input {key!r} must have first dimension {count}")
    trajectory, mask = cache["trajectory"], cache["valid_mask"]
    if (not isinstance(trajectory, torch.Tensor) or not trajectory.is_floating_point()
            or trajectory.ndim != 3 or trajectory.shape[0] != count or trajectory.shape[-1] != 4):
        raise ValueError("Source cache trajectory must be floating [N,T,4]")
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.shape != trajectory.shape[:2]):
        raise ValueError("Source cache valid_mask must be bool [N,T]")
    index = {sample_id: i for i, sample_id in enumerate(sample_ids)}
    for sample_id in source_ids:
        i = index[sample_id]
        if (mask[i, 1:] & ~mask[i, :-1]).any():
            raise ValueError(f"Source sample {sample_id} valid_mask must be a contiguous prefix")
        if not mask[i].any():
            raise ValueError(f"Source sample {sample_id} has no valid target points")
        if not torch.isfinite(trajectory[i][mask[i]]).all():
            raise ValueError(f"Source sample {sample_id} has non-finite supervised targets")
        for key in INPUT_KEYS:
            if not torch.isfinite(inputs[key][i]).all():
                raise ValueError(f"Source sample {sample_id} input {key!r} is non-finite")
    return cache, source_ids, index


def batch(cache, index, sample_ids, config, device):
    rows = [index[sample_id] for sample_id in sample_ids]
    inputs = {key: cache["inputs"][key][rows].to(device) for key in INPUT_KEYS}
    y = cache["trajectory"][rows].to(device)
    mask = cache["valid_mask"][rows].to(device)
    y = torch.where(mask[..., None], y, torch.zeros_like(y))
    return inputs, y, mask


def train_episode(model, optimizer, support_batch, query_batch, config, device):
    sx, sy, sm, support_ids = support_batch
    qx, qy, qm, query_ids = query_batch
    sx = config.observation_normalizer({key: value.to(device) for key, value in sx.items()})
    qx = config.observation_normalizer({key: value.to(device) for key, value in qx.items()})
    sy, sm = sy.to(device), sm.to(device)
    qy, qm = qy.to(device), qm.to(device)
    optimizer.zero_grad(set_to_none=True)
    support_loss, support_features, support_weights = model.source_losses(sx, sy, sm)
    query_loss, query_features, query_weights = model.source_losses(qx, qy, qm)
    router_loss = model.router.episodic_loss(
        support_features, support_weights, query_features, query_weights)
    loss = (support_loss.mean() + query_loss.mean()) / 2 + router_loss
    if not torch.isfinite(loss):
        raise ValueError("Non-finite source episode loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    return {"support_ids": list(support_ids), "query_ids": list(query_ids),
            "support_loss": float(support_loss.detach().mean()),
            "query_loss": float(query_loss.detach().mean()),
            "router_loss": float(router_loss.detach()), "loss": float(loss.detach())}


def main():
    from models.diffusion.planner import Diffusion_Planner
    from models.diffusion.prototype_flow import PrototypeFlowPlanner
    from utils.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--args", required=True, help="Original DP args.json with normalizers")
    parser.add_argument("--checkpoint", required=True, help="Original DP checkpoint with EMA weights")
    source_mode = parser.add_mutually_exclusive_group(required=True)
    source_mode.add_argument("--cache", help="DP-format cache containing immutable sample_ids")
    source_mode.add_argument("--nuplan-dir", help="Directory of official nuPlan NPZ files or their packed shards")
    manifests = parser.add_mutually_exclusive_group()
    manifests.add_argument("--nuplan-manifest", help="Canonical JSON list of training NPZ filenames")
    manifests.add_argument("--nuplan-split-run", help="Frozen log split producer for the million-window pack")
    parser.add_argument("--nuplan-pack-manifest", help="NPZ shard manifest in --nuplan-dir")
    parser.add_argument("--support-car-logs", help="Reviewed training car log stems to check against the source split")
    parser.add_argument("--val-navigation-manifest", help="Frozen Tartan target validation tasks")
    parser.add_argument("--scenario-root", help="ScenarioNet root for target validation")
    parser.add_argument("--map-root", help="Native map root for target validation")
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, help="Number of bounded source episode updates")
    parser.add_argument("--epochs", type=int, help="Full-source epochs; each epoch visits every manifest row once")
    parser.add_argument("--workers", type=int, default=4, help="Full-source DataLoader workers")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--support-size", type=int, default=5)
    parser.add_argument("--query-size", type=int)
    parser.add_argument("--prototype-count", type=int, default=32)
    parser.add_argument("--prototype-dim", type=int, default=16)
    parser.add_argument("--prototype-sigma", type=float, default=0.1)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--code-commit", help="Source checkout commit when deploying without Git metadata")
    args = parser.parse_args()
    full_source = args.nuplan_dir is not None
    if args.support_car_logs and not args.nuplan_split_run:
        parser.error("--support-car-logs requires --nuplan-split-run")
    if args.support_size < 1 or args.query_size is None or args.query_size < 1:
        parser.error("support-size and query-size must be positive")
    if full_source:
        if not (args.nuplan_manifest or args.nuplan_split_run) or args.updates is not None or not args.epochs or args.epochs < 1:
            parser.error("Full-source mode requires a training manifest or split run, and positive --epochs, without --updates")
        if args.nuplan_split_run and not args.nuplan_pack_manifest:
            parser.error("--nuplan-split-run requires --nuplan-pack-manifest")
        if args.epochs > 500:
            parser.error("Full-source mode is capped at 500 epochs")
        if not all((args.val_navigation_manifest, args.scenario_root, args.map_root)):
            parser.error("Full-source mode requires frozen target validation manifest, scenario root, and map root")
        if args.workers < 0:
            parser.error("workers must be nonnegative")
    elif (any((args.nuplan_manifest, args.nuplan_split_run, args.nuplan_pack_manifest))
          or args.epochs is not None or args.updates is None or args.updates < 1
          or any((args.val_navigation_manifest, args.scenario_root, args.map_root))):
        parser.error("Bounded cache mode requires --updates and forbids nuPlan options and --epochs")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"Requested device {args.device!r} but CUDA is unavailable")
    if (min(args.prototype_count, args.prototype_dim, args.flow_steps) < 1
            or not math.isfinite(args.prototype_sigma) or args.prototype_sigma <= 0):
        parser.error("prototype-count, prototype-dim, flow-steps, and prototype-sigma must be positive")

    base_args = json.loads(Path(args.args).read_text())
    if base_args.get("planner", "dp") != "dp" or base_args.get("diffusion_model_type") != "x_start":
        parser.error("--args must describe the original DP x_start model")
    model_args = {**base_args, "planner": "prototype_flow", "prototype_count": args.prototype_count,
                  "prototype_dim": args.prototype_dim, "prototype_sigma": args.prototype_sigma,
                  "flow_steps": args.flow_steps}
    dp_config = Config(args.args, None)
    config = Config(args.args, None)
    config.planner = "prototype_flow"
    config.diffusion_model_type = model_args["diffusion_model_type"] = "velocity"
    config.prototype_count = model_args["prototype_count"]
    config.prototype_dim = model_args["prototype_dim"]
    config.prototype_sigma = model_args["prototype_sigma"]
    config.flow_steps = model_args["flow_steps"]
    config.device = args.device

    def open_training_set(manifest):
        dataset = NuPlanPrototypeDataset(args.nuplan_dir, manifest, config, pack_manifest=args.nuplan_pack_manifest)
        if len(dataset) <= args.support_size:
            parser.error("Full source requires at least one query in addition to the support windows")
        return dataset

    if full_source:
        dataset = open_training_set(args.nuplan_manifest) if args.nuplan_manifest else None
        source_size = len(dataset) if dataset is not None else None
    else:
        cache, source_ids, index = load_source_cache(args.cache)
        source_size = len(source_ids)
        if args.support_size + args.query_size > source_size:
            parser.error(f"support-size + query-size exceeds source sample count ({source_size})")
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if full_source:
        from scripts.evaluate_transfer import load_native_tasks, validate_native_map
        from scripts.train_transfer import SPLSelection, strict_navigation_validate
        from evaluation.native_navigation import NavigationMap

        records = load_native_tasks(args.val_navigation_manifest, args.scenario_root, "val")
        navigation = NavigationMap(args.map_root)
        validate_native_map(navigation)
        selection = SPLSelection(min_epochs=30, patience=8)

    source_model = Diffusion_Planner(dp_config)
    load_pretrained(source_model, args.checkpoint, "ema_state_dict", base_args)
    model = PrototypeFlowPlanner(config)
    initialization = initialize_prototype_from_dp(model, source_model)
    model.to(device)
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = random.Random(args.seed)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    publish(model_args, output / "model_args.json", is_json=True)
    commit = record_source_snapshot(output, args.code_commit)
    run = {**vars(args), "command": [sys.executable, *sys.argv], "commit": commit,
           "python": sys.version, "torch": torch.__version__, "device": str(device),
           "source_size": source_size, "checkpoint_weights": "ema_state_dict",
           **initialization,
           "learning_rate": 1e-4, "weight_decay": 1e-4, "gradient_clip_norm": 5.0,
           "precision": "fp32", "episode_budget": args.updates if not full_source else None}
    if not full_source:
        run["source_ids"] = source_ids
    publish(run, output / "run.json", is_json=True)

    if full_source:
        completed_updates = 0
        publish({"status": "epoch0_navigation", "completed_epochs": 0, "updates": 0,
                 "validation_tasks": len(records), "inference_seeds": [11, 23, 47]},
                output / "metrics.json", is_json=True)
        model.eval()
        rows, metrics = strict_navigation_validate(model, config, records, [11, 23, 47], navigation)
        publish({"epoch": 0, "metrics": metrics, "rollouts": rows}, output / "zero_shot.json", is_json=True)
        if args.nuplan_split_run:
            from datasets.nuplan_split import wait_for_train_manifest

            publish({"status": "waiting_for_source_split", "completed_epochs": 0, "updates": 0},
                    output / "metrics.json", is_json=True)
            manifest = output / "nuplan_train_windows.json"
            split = wait_for_train_manifest(args.nuplan_split_run, manifest, args.nuplan_pack_manifest,
                                            support_logs=args.support_car_logs)
            dataset = open_training_set(manifest)
            source_size = len(dataset)
            run.update(source_size=source_size, nuplan_manifest=str(manifest), source_split=split)
            publish(run, output / "run.json", is_json=True)
        publish({"status": "training", "completed_epochs": 0, "updates": 0, "source_size": source_size},
                output / "metrics.json", is_json=True)
        model.train()
        with (output / "epochs.jsonl").open("x") as epoch_log:
            previous_updates = 0
            for epoch in range(1, args.epochs + 1):
                batch_sampler = full_source_batches(
                    source_size, args.support_size, args.query_size, args.seed, epoch)
                loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=args.workers)
                epoch_loss_sum = 0.
                epoch_rows = 0
                for inputs, targets, masks, sample_ids in loader:
                    support_count = args.support_size
                    support_inputs = {key: values[:support_count] for key, values in inputs.items()}
                    query_inputs = {key: values[support_count:] for key, values in inputs.items()}
                    result = train_episode(
                        model, optimizer,
                        (support_inputs, targets[:support_count], masks[:support_count], sample_ids[:support_count]),
                        (query_inputs, targets[support_count:], masks[support_count:], sample_ids[support_count:]),
                        config, device)
                    epoch_rows += len(sample_ids)
                    completed_updates += 1
                    epoch_loss_sum += result["loss"]
                    if completed_updates == 1 or completed_updates % 1000 == 0:
                        publish({"status": "training", "completed_epochs": epoch - 1, "epoch": epoch,
                                 "updates": completed_updates, "epoch_rows": epoch_rows,
                                 "source_size": source_size, "last_loss": result["loss"]},
                                output / "metrics.json", is_json=True)
                if epoch_rows != source_size:
                    raise ValueError(f"Epoch {epoch} covered {epoch_rows} of {source_size} manifest rows")
                publish({"model": model.state_dict(), "model_args": model_args,
                         "optimizer": optimizer.state_dict(), "epoch": epoch,
                         "updates": completed_updates, "seed": args.seed,
                         "checkpoint_weights": "ema_state_dict"}, output / "last.pt")
                epoch_updates = completed_updates - previous_updates
                metrics = {"status": "running", "completed_epochs": epoch,
                           "updates": completed_updates, "source_size": source_size,
                           "epoch_rows": epoch_rows, "epoch_updates": epoch_updates,
                           "permutation_seed": args.seed + epoch,
                           "mean_loss": epoch_loss_sum / epoch_updates}
                previous_updates = completed_updates
                stop_reason = "max_epochs" if epoch == args.epochs else None
                if epoch % 5 == 0 or epoch == args.epochs:
                    model.eval()
                    rows, validation = strict_navigation_validate(
                        model, config, records, [11, 23, 47], navigation)
                    improved, stop = selection.update(epoch, float(validation["spl"]))
                    publish(rows, output / f"validation_epoch_{epoch}.json", is_json=True)
                    metrics["validation"] = validation
                    if improved:
                        publish({"model": model.state_dict(), "model_args": model_args,
                                 "epoch": epoch, "updates": completed_updates,
                                 "navigation_metrics": validation,
                                 "selection": "highest_target_task_spl_then_earliest_epoch"},
                                output / "navigation_best.pt")
                    metrics["best_validation"] = selection.best
                    metrics["stale_validation_checks"] = selection.stale
                    if epoch >= 30 and stop:
                        stop_reason = "navigation_patience"
                    model.train()
                metrics["stop_reason"] = stop_reason
                epoch_log.write(json.dumps(metrics) + "\n")
                epoch_log.flush()
                publish(metrics, output / "metrics.json", is_json=True)
                print(json.dumps(metrics), flush=True)
                if stop_reason == "navigation_patience":
                    break
        publish({**metrics, "status": "complete"}, output / "metrics.json", is_json=True)
    else:
        losses = []
        for update in range(1, args.updates + 1):
            episode = rng.sample(source_ids, args.support_size + args.query_size)
            support_ids, query_ids = episode[:args.support_size], episode[args.support_size:]
            result = train_episode(
                model, optimizer,
                (*batch(cache, index, support_ids, config, device), support_ids),
                (*batch(cache, index, query_ids, config, device), query_ids), config, device)
            losses.append({"update": update, **result})
            if update % 10 == 0 or update == args.updates:
                print(json.dumps({"update": update, "loss": result["loss"]}), flush=True)
                publish({"model": model.state_dict(), "model_args": model_args,
                         "optimizer": optimizer.state_dict(), "updates": update,
                         "seed": args.seed, "checkpoint_weights": "ema_state_dict"},
                        output / "last.pt")
                publish({"status": "running", "updates": update, "episodes": losses},
                        output / "metrics.json", is_json=True)
        publish({"status": "complete", "updates": args.updates, "episodes": losses},
                output / "metrics.json", is_json=True)


if __name__ == "__main__":
    main()
