"""Train nuPlan scene routing and car execution adapters for fixed shape prototypes."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random


def source_rank_batches(size, batch_size, rank, world_size, seed, epoch):
    """Yield each rank's slice of seeded global batches, including the true tail."""
    if (type(size) is not int or size < 1 or type(batch_size) is not int or batch_size < 1
            or type(world_size) is not int or world_size < 1
            or type(rank) is not int or not 0 <= rank < world_size
            or type(seed) is not int or type(epoch) is not int or epoch < 0):
        raise ValueError("Invalid source batch dimensions or seed")
    order = random.Random(seed + epoch).sample(range(size), size)
    global_batch = batch_size * world_size
    for start in range(0, size, global_batch):
        indices = order[start:start + global_batch]
        count = len(indices)
        local = indices[rank * batch_size:(rank + 1) * batch_size]
        local_count = len(local)
        if not local:
            local = [indices[0]]
        yield local, local_count, count


def source_batch_scale(local_count, global_count, world_size):
    """Scale local mean loss so DDP averaging gives the true global sample mean."""
    if (type(local_count) is not int or type(global_count) is not int or type(world_size) is not int
            or local_count < 0 or global_count < 1 or world_size < 1 or local_count > global_count):
        raise ValueError("Invalid source batch counts")
    return world_size * local_count / global_count if local_count else 0.0


def _checkpoint(model, model_args, epoch, updates, args, shape_prototypes):
    return {
        "model": model.state_dict(),
        "model_args": model_args,
        "stage": "shape_source",
        "epoch": epoch,
        "updates": updates,
        "shape_variant": args.shape_variant,
        "shape_variant_settings": {
            key: value for key, value in model_args.items()
            if key.startswith("prototype_") and key not in (
                "prototype_shape_centers", "prototype_shape_format", "prototype_count", "prototype_mode")
        },
        "initialization_checkpoint": args.checkpoint,
        "shape_prototypes": shape_prototypes,
    }


def main(argv=None):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader

    from datasets.nuplan_prototype import NuPlanPrototypeDataset
    from engine.dp_prototype_training import ShapeSourceTrainingLoss
    from engine.training_utils import publish
    from scripts.train_dp_prototype import initialize_shape_planner
    from scripts.train_transfer import record_source_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--args", required=True)
    parser.add_argument("--checkpoint", required=True, help="Official DP checkpoint with EMA weights")
    parser.add_argument("--shape-prototypes", required=True, help="Saved nuPlan shape cluster JSON")
    parser.add_argument("--shape-labels", help="Frozen labels.npy in the dictionary's source manifest order")
    parser.add_argument("--shape-variant", choices=("baseline", "sinkhorn", "bounded_residual",
                                                      "invariant_distillation", "semantic_preservation"),
                        default="baseline")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True, help="JSON list of relative NPZ names")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--workers", type=int, default=0, help="Source NPZ data loading workers")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-rank source batch size")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--router-loss-weight", type=float, default=1.)
    parser.add_argument("--code-commit")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if (args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0 or not math.isfinite(args.router_loss_weight)
            or args.router_loss_weight <= 0):
        parser.error("epochs, batch size, learning rate and router loss weight must be positive")

    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"invalid --device: {exc}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA was requested but is unavailable")
        if "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size:
        parser.error("Invalid distributed rank configuration")
    if world_size > 1:
        print(json.dumps({"status": "distributed_init", "rank": rank, "world_size": world_size,
                          "device": str(device)}), flush=True)
        if device.type == "cuda":
            dist.init_process_group("nccl")
        else:
            dist.init_process_group("gloo")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    print(json.dumps({"status": "initializing_source_model", "rank": rank,
                      "shape_variant": args.shape_variant, "checkpoint": args.checkpoint}), flush=True)
    model, config, model_args = initialize_shape_planner(
        args.args, args.checkpoint, args.shape_prototypes, device, shape_variant=args.shape_variant)
    shape_variant_settings = {
        key: value for key, value in model_args.items()
        if key.startswith("prototype_") and key not in (
            "prototype_shape_centers", "prototype_shape_format", "prototype_count", "prototype_mode")
    }
    model.to(device).eval().requires_grad_(True)
    model.noise_templates.requires_grad_(False)
    model.domain_adapters["dog"].requires_grad_(False)
    if args.shape_variant in ("bounded_residual", "semantic_preservation"):
        model.domain_residual_heads["dog"].requires_grad_(False)

    manifest = Path(args.manifest).resolve(strict=True)
    artifact = json.loads(Path(args.shape_prototypes).read_text(encoding="utf-8"))
    pack_manifest = artifact.get("source_pack_manifest")
    if pack_manifest is not None:
        if (Path(args.data_root).resolve(strict=True) != Path(artifact["source_root"]).resolve(strict=True)
                or manifest != Path(artifact["source_manifest"]).resolve(strict=True)):
            raise ValueError("Packed training must use the shape dictionary's source root and manifest")
    print(json.dumps({"status": "loading_source_manifest", "rank": rank,
                      "manifest": str(manifest), "source_pack_manifest": pack_manifest}), flush=True)
    dataset = NuPlanPrototypeDataset(args.data_root, manifest, config, pack_manifest=pack_manifest)
    if dataset.packed_source is not None:
        dataset.packed_source.keep_shards_open = True
    if len(dataset) < 1:
        raise ValueError("Source manifest is empty")
    with manifest.open(encoding="utf-8") as stream:
        manifest_rows = json.load(stream)
    if len(manifest_rows) != len(dataset):
        raise ValueError("Dataset length differs from source manifest")
    source_labels = None
    if args.shape_labels:
        label_path = Path(args.shape_labels).resolve(strict=True)
        if (label_path.parent != Path(args.shape_prototypes).resolve(strict=True).parent
                or manifest != Path(artifact["source_manifest"]).resolve(strict=True)
                or dataset.root != Path(artifact["source_root"]).resolve(strict=True)):
            raise ValueError("Frozen labels require the matching dictionary directory, manifest and root")
        values = np.load(label_path, allow_pickle=False)
        if (values.shape != (len(dataset),) or values.dtype != np.int64
                or values.min() < 0 or values.max() >= artifact["count"]
                or np.bincount(values, minlength=artifact["count"]).tolist() != artifact["cluster_counts"]):
            raise ValueError("Frozen labels differ from the dictionary population")
        source_labels = torch.from_numpy(values)
    print(json.dumps({"status": "source_dataset_ready", "rank": rank,
                      "samples": len(dataset), "batch_size_per_rank": args.batch_size}), flush=True)

    loss_module = ShapeSourceTrainingLoss(model, router_loss_weight=args.router_loss_weight)
    if world_size > 1:
        loss_module = DistributedDataParallel(
            loss_module,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
    trainable = [parameter for parameter in loss_module.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("Shape source training has no trainable parameters")
    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)

    output = Path(args.output)
    primary = rank == 0
    if primary:
        output.mkdir(parents=True, exist_ok=False)
        (output / "model_args.json").write_text(json.dumps(model_args, indent=2) + "\n", encoding="utf-8")
        commit = record_source_snapshot(output, args.code_commit)
        run = {
            **vars(args),
            "code_commit": commit,
            "source_pack_manifest": pack_manifest,
            "manifest_sample_count": len(dataset),
            "precision": "fp32",
            "world_size": world_size,
            "global_batch_size": args.batch_size * world_size,
            "initialization_weights": "official_ema_state_dict",
            "shape_prototypes": str(Path(args.shape_prototypes).resolve(strict=True)),
            "shape_variant": args.shape_variant,
            "shape_variant_settings": shape_variant_settings,
            "model_mode": "eval_with_grad",
            "checkpoint_selection": "fixed_epochs_final",
            "validation_selection": None,
            "trainable_parameters": [name for name, parameter in model.named_parameters()
                                      if parameter.requires_grad],
        }
        publish(run, output / "run.json", is_json=True)
        publish(_checkpoint(model, model_args, 0, 0, args, artifact), output / "initial.pt")
    if world_size > 1:
        dist.barrier()

    history = []
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.eval()
        from engine.dp_prototype_training import SHAPE_AUXILIARY_METRICS
        auxiliary_names = (("auxiliary_loss",) + SHAPE_AUXILIARY_METRICS[args.shape_variant]
                           if args.shape_variant != "baseline" else ())
        totals = torch.zeros(5 + len(auxiliary_names), dtype=torch.float64, device=device)
        sample_count = 0
        completed = 0
        batches = list(source_rank_batches(len(dataset), args.batch_size, rank, world_size,
                                           args.seed, epoch))
        optimizer.zero_grad(set_to_none=True)
        loader = DataLoader(dataset, batch_sampler=[indices for indices, _, _ in batches],
                            num_workers=args.workers, generator=torch.Generator().manual_seed(args.seed + epoch))
        for (indices, local_count, global_count), rows in zip(batches, loader):
            inputs, target, mask, _ = rows
            inputs = config.observation_normalizer({key: value.to(device) for key, value in inputs.items()})
            target, mask = target.to(device), mask.to(device)
            noise = torch.randn(
                (len(target), config.predicted_neighbor_num, config.future_len, 4),
                device=device, dtype=torch.float32,
            ) * 0.5
            labels = source_labels[indices].to(device) if source_labels is not None else None
            loss, info = loss_module((inputs, target, mask), noise, labels=labels)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite source loss at epoch {epoch}")
            scale = source_batch_scale(local_count, global_count, world_size)
            (loss * scale).backward()
            if local_count:
                n = float(local_count)
                totals[:3] += torch.stack((
                    loss.detach().double(),
                    info["reconstruction_loss"].detach().double(),
                    info["router_loss"].detach().double(),
                )) * n
                totals[3] += info["correct"].detach().double()
                totals[4] += n
                if auxiliary_names:
                    totals[5:] += torch.stack([info[name].detach().double()
                                                for name in auxiliary_names]) * n
                sample_count += local_count
            updates += 1
            completed += global_count

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=True)
            if not torch.isfinite(grad_norm):
                raise ValueError(f"Non-finite source gradient at epoch {epoch}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if primary and (updates == 1 or updates % 100 == 0):
                progress = {"status": "training", "epoch": epoch, "updates": updates,
                            "samples_completed_this_epoch": completed,
                            "samples_per_epoch": len(dataset), "gradient_norm": float(grad_norm)}
                publish(progress, output / "progress.json", is_json=True)
                print(json.dumps(progress), flush=True)

        if world_size > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            count_tensor = torch.tensor(sample_count, dtype=torch.int64, device=device)
            dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
            sample_count = int(count_tensor.item())
        if sample_count != len(dataset) or int(totals[4].item()) != sample_count:
            raise ValueError(f"Epoch {epoch} visited {sample_count} source rows; expected {len(dataset)}")
        if primary:
            denominator = float(sample_count)
            row = {
                "epoch": epoch,
                "updates": updates,
                "samples": sample_count,
                "loss": float(totals[0].item() / denominator),
                "reconstruction_loss": float(totals[1].item() / denominator),
                "router_loss": float(totals[2].item() / denominator),
                "router_accuracy": float(totals[3].item() / denominator),
            }
            row.update({name: float(totals[5 + index].item() / denominator)
                        for index, name in enumerate(auxiliary_names)})
            if not all(math.isfinite(row[key]) for key in
                       ("loss", "reconstruction_loss", "router_loss", "router_accuracy")):
                raise ValueError(f"Non-finite epoch metrics at epoch {epoch}")
            if not 0 <= row["router_accuracy"] <= 1:
                raise ValueError("Source router accuracy is outside [0, 1]")
            history.append(row)
            checkpoint = _checkpoint(model, model_args, epoch, updates, args, artifact)
            publish(checkpoint, output / "last.pt")
            publish(history, output / "metrics.json", is_json=True)
            publish({"status": "training", **row}, output / "progress.json", is_json=True)
            print(json.dumps(row), flush=True)
        if world_size > 1:
            dist.barrier()

    if dataset.packed_source is not None:
        dataset.packed_source.close()
    if primary:
        publish(_checkpoint(model, model_args, args.epochs, updates, args, artifact), output / "final.pt")
        publish({"status": "complete", "epoch": args.epochs, "updates": updates,
                 "samples_per_epoch": len(dataset)}, output / "progress.json", is_json=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
