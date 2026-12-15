"""Train paired prototypes and routing in separate stages or jointly with the DP."""

import argparse
from collections import Counter
from contextlib import nullcontext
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
from datasets.nuplan_prototype import NuPlanPrototypeDataset
from datasets.transforms.trajectory_shape import P8_FORMAT, load_shape_prototypes
from engine.checkpoint import load_pretrained
from engine.dp_prototype_training import (
    combine_pair_errors, pair_errors, PairedTrainingLoss, PairedShapeTrainingLoss, reallocate_shape,
)
from engine.training_utils import publish
from models.diffusion.dp_prototype import DPPrototypePlanner
from models.diffusion.planner import Diffusion_Planner
from scripts.evaluate_open_loop import evaluate_open_loop_model, load_open_loop_tasks
from scripts.evaluate_transfer import TASK_COUNTS
from scripts.train_transfer import (
    record_source_snapshot, reviewed_prefix, sample_batch,
)
from utils.config import Config


VALIDATION_SELECTION = "lowest_mean_ade_fde_then_earliest_epoch"


SHAPE_VARIANTS = ("baseline", "sinkhorn", "bounded_residual", "invariant_distillation",
                  "semantic_preservation")


def initialize_shape_planner(args_path, dp_checkpoint, shape_artifact, device, *, shape_variant="baseline"):
    input_args = json.loads(Path(args_path).read_text())
    config = Config(args_path, None)
    if config.planner != "dp" or config.diffusion_model_type != "x_start":
        raise ValueError("Shape initialization requires the official DP x_start configuration")
    shapes = load_shape_prototypes(shape_artifact)
    if shapes.get("converged") is not True:
        raise ValueError("Shape source training requires a converged dictionary")
    if shapes["num_points"] != config.future_len:
        raise ValueError("Shape dictionary horizon differs from the DP future length")
    config.device = str(device)
    dp = Diffusion_Planner(config)
    load_pretrained(dp, dp_checkpoint, "ema_state_dict", input_args)
    shape_args = {"planner": "dp_prototype", "prototype_mode": "paired_shape",
                  "prototype_count": shapes["count"], "dp_sampling_mode": "direct",
                  "prototype_shape_centers": shapes["centers"],
                  "prototype_shape_format": shapes["format"]}
    if shape_variant not in SHAPE_VARIANTS:
        raise ValueError(f"Unknown shape variant: {shape_variant}")
    if shape_variant != "baseline":
        shape_args["prototype_shape_variant"] = shape_variant
        if shape_variant == "sinkhorn":
            shape_args.update(prototype_sinkhorn_epsilon=0.5,
                              prototype_sinkhorn_iterations=1000,
                              prototype_sinkhorn_tolerance=1e-5)
        if shape_variant in ("bounded_residual", "semantic_preservation"):
            shape_args.update(prototype_residual_rank=4, prototype_residual_bound=0.1,
                              prototype_residual_smoothness_weight=0.01)
        if shape_variant == "semantic_preservation":
            shape_args.update(prototype_semantic_margin_fraction=0.5,
                              prototype_semantic_weight=1.0)
        if shape_variant == "invariant_distillation":
            shape_args.update(prototype_invariance_hidden_dim=128,
                              prototype_invariance_weight=1.0,
                              prototype_invariance_views=[[1., 1.], [.5, 1.], [2., 1.],
                                                          [1., .5], [1., 2.]])
    model_args = {**input_args, **shape_args}
    for name, value in shape_args.items():
        setattr(config, name, value)
    model = DPPrototypePlanner(config)
    model.encoder.load_state_dict(dp.encoder.state_dict(), strict=True)
    model.decoder.load_state_dict(dp.decoder.state_dict(), strict=True)
    return model.to(device).eval(), config, model_args


class OpenLoopSelection:
    def __init__(self, min_epochs=30, patience=8):
        self.min_epochs = min_epochs
        self.patience = patience
        self.best = None
        self.stale = 0

    def update(self, epoch, score):
        if not math.isfinite(score) or score < 0:
            raise ValueError("Validation ADE/FDE score must be finite and nonnegative")
        improved = self.best is None or score < self.best["score"]
        if improved:
            self.best = {"epoch": epoch, "score": score}
            self.stale = 0
        elif epoch >= self.min_epochs:
            self.stale += 1
        return improved, epoch >= self.min_epochs and self.stale >= self.patience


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
    parser.add_argument("--stage", choices=("templates", "router", "joint"), required=True)
    parser.add_argument("--args", required=True)
    parser.add_argument("--checkpoint", required=True, help="Official DP checkpoint, ema_state_dict")
    parser.add_argument("--template-checkpoint", help="Initial or learned templates for router training")
    parser.add_argument("--shape-prototypes", help="5.3 nuPlan arc-length prototype dictionary")
    parser.add_argument("--shape-source-checkpoint", help="5.3 shape_source final checkpoint")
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
    parser.add_argument("--prototype-mode", choices=("noise", "deformable", "paired_shape"), default="noise")
    parser.add_argument("--shape-variant", choices=SHAPE_VARIANTS, default="baseline")
    parser.add_argument("--shape-adaptation", choices=("b1", "b2", "b3", "b4"))
    parser.add_argument("--router-variant", choices=("r1",), help="B1 geometry-aware Router")
    parser.add_argument("--reallocation-shapes", help="Full P/8 train shapes.npy for b3 and b4")
    parser.add_argument("--goal-weight", type=float, help="Paired P/8 endpoint penalty per square metre")
    parser.add_argument("--global-dog-batch", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    parser.add_argument("--deformation-rank", type=int, default=4)
    parser.add_argument("--prototype-basis-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--pair-error-reduction", choices=("mean", "max"), default="mean")
    parser.add_argument("--router-loss-weight", type=float, default=1.)
    parser.add_argument("--pair-alignment-weight", type=float, default=1.)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--val-data-root")
    parser.add_argument("--val-manifest", help="NPZ file list for the fixed validation split")
    parser.add_argument("--val-task-manifest", help="Original frozen validation tasks, in their original order")
    parser.add_argument("--validation-every-epochs", type=int, default=5)
    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    args = parser.parse_args()
    if (args.epochs < 1 or args.chunk_size < 1 or args.prototype_count < 1
            or not math.isfinite(args.temperature) or args.temperature <= 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.router_loss_weight) or args.router_loss_weight <= 0):
        parser.error("Require positive epochs, chunk size, prototype count, temperature, learning rate and router loss weight")
    if args.stage in ("router", "joint"):
        if not all((args.val_data_root, args.val_manifest, args.val_task_manifest)):
            parser.error("Router and joint training require open-loop validation inputs")
        if args.stage == "router" and not args.template_checkpoint:
            parser.error("Router training requires a template checkpoint")
        if not 1 <= args.min_epochs <= args.epochs or args.validation_every_epochs < 1 or args.early_stop_patience < 1:
            parser.error("Invalid open-loop selection settings")
    if args.stage != "router" and args.template_checkpoint:
        parser.error("Template and joint training start from the official DP and freshly initialized templates")
    if args.stage == "joint" and not args.train_dp:
        parser.error("Joint training requires --train-dp")
    if args.stage != "joint" and args.router_loss_weight != 1.:
        parser.error("--router-loss-weight is only configurable for joint training")
    if args.prototype_mode == "deformable" and (args.sampling_mode != "direct" or not args.train_dp):
        parser.error("Deformable prototypes require --sampling-mode direct --train-dp")
    if args.prototype_mode == "paired_shape":
        if (args.stage != "joint" or args.sampling_mode != "direct" or not args.train_dp
                or not args.shape_prototypes or not args.shape_source_checkpoint):
            parser.error("paired_shape requires joint/direct/train-dp, shape-prototypes and shape-source-checkpoint")
        if args.pair_error_reduction != "mean":
            parser.error("paired_shape uses separate per-domain reconstruction with mean pair reduction")
        if not math.isfinite(args.pair_alignment_weight) or args.pair_alignment_weight < 0:
            parser.error("pair-alignment-weight must be finite and nonnegative")
    elif args.shape_variant != "baseline" or args.shape_prototypes or args.shape_source_checkpoint or args.pair_alignment_weight != 1.:
        parser.error("Shape dictionary, source checkpoint and pair alignment settings require paired_shape")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.shape_adaptation and (args.prototype_mode != "paired_shape" or args.shape_variant != "baseline"
                                  or args.goal_weight is None or args.prototype_count != 16
                                  or args.temperature != 1 or world_size != 1):
        parser.error("5.8 requires single-device paired_shape baseline, K=16, Goal and temperature 1")
    if args.router_variant and args.shape_adaptation != "b1":
        parser.error("--router-variant r1 requires --shape-adaptation b1")
    reallocate = args.shape_adaptation in ("b3", "b4")
    if bool(args.reallocation_shapes) != reallocate:
        parser.error("--reallocation-shapes is required exactly for b3 and b4")
    if reallocate and args.epochs < 11:
        parser.error("b3 and b4 require at least 11 epochs")
    if args.global_dog_batch != world_size and (
            world_size != 1 or args.prototype_mode != "paired_shape" or args.global_dog_batch < 1):
        parser.error("Dog accumulation requires single-device paired_shape and a positive batch size")
    if args.goal_weight is not None and (args.prototype_mode != "paired_shape"
                                         or not math.isfinite(args.goal_weight) or args.goal_weight <= 0):
        parser.error("--goal-weight requires paired_shape and a positive finite value")
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        print(json.dumps({"status": "distributed_init", "rank": rank, "world_size": world_size}), flush=True)
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    primary = rank == 0
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(json.dumps({"status": "initializing_training_model", "rank": rank,
                      "stage": args.stage, "shape_variant": args.shape_variant}), flush=True)
    if args.prototype_mode == "paired_shape":
        model, config, model_args = initialize_shape_planner(
            args.args, args.checkpoint, args.shape_prototypes, "cuda", shape_variant=args.shape_variant)
        shape_variant_settings = {
            key: value for key, value in model_args.items()
            if key.startswith("prototype_") and key not in (
                "prototype_shape_centers", "prototype_shape_format", "prototype_count", "prototype_mode")
        }
        if config.prototype_count != args.prototype_count:
            parser.error("prototype-count differs from the shape dictionary")
        source = load_pretrained(model, args.shape_source_checkpoint, "model", model_args)
        if source.get("stage") != "shape_source":
            parser.error("Shape joint training requires a shape_source checkpoint")
        if source.get("shape_variant", "baseline") != args.shape_variant:
            parser.error("Shape source checkpoint variant differs from the requested joint variant")
        if args.goal_weight is not None:
            if model.shape_format != P8_FORMAT:
                parser.error("--goal-weight requires a P/8 dictionary")
            model.goal_weight = args.goal_weight
            model_args["prototype_goal_weight"] = args.goal_weight
            shape_variant_settings["prototype_goal_weight"] = args.goal_weight
        if args.shape_adaptation:
            model.enable_shape_adaptation(args.shape_adaptation, router_variant=args.router_variant)
            model_args["prototype_adaptation"] = args.shape_adaptation
            shape_variant_settings["prototype_adaptation"] = args.shape_adaptation
            if args.router_variant:
                model_args["prototype_router_variant"] = args.router_variant
                shape_variant_settings["prototype_router_variant"] = args.router_variant
        reference = {}
    else:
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
        if args.prototype_mode == "deformable":
            geometry_args = {"prototype_mode": args.prototype_mode, "deformation_rank": args.deformation_rank,
                             "prototype_basis_size": args.prototype_basis_size}
            model_args.update(geometry_args)
            for name, value in geometry_args.items():
                setattr(config, name, value)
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
                key in ("noise_templates", "deformation_basis", "phase", "smooth_basis")
                or key.startswith("parameter_head.") or (key.startswith("decoder.")
                and not key.startswith("decoder.decoder.dit.route_encoder."))))
        }
    elif args.stage == "router":
        reference["noise_templates"] = model.noise_templates.detach().cpu().clone()
    if args.prototype_mode == "paired_shape":
        model.noise_templates.requires_grad_(False)
        reference = {key: model.state_dict()[key].detach().cpu().clone()
                     for key in ("noise_templates", "prototype_distances")}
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
        if args.stage in ("router", "joint") and previous_run.get("validation_selection") != VALIDATION_SELECTION:
            raise ValueError("Resume requires the same validation ADE/FDE selection protocol")
        for key, value in vars(args).items():
            previous_value = previous_run.get(key, "mean" if key == "pair_error_reduction" else None)
            if key == "sampling_mode":
                previous_value = previous_run.get(key, "legacy")
            if key in ("router_loss_weight", "pair_alignment_weight"):
                previous_value = previous_run.get(key, 1.)
            if key == "shape_variant":
                previous_value = previous_run.get(key, "baseline")
            if key in ("prototype_mode", "deformation_rank", "prototype_basis_size"):
                previous_value = previous_run.get(key, {"prototype_mode": "noise", "deformation_rank": 4,
                                                        "prototype_basis_size": 8}[key])
            if key in ("args", "checkpoint", "template_checkpoint", "shape_prototypes",
                       "shape_source_checkpoint", "cache", "pairs",
                       "val_data_root", "val_manifest", "val_task_manifest"):
                previous_value = relocated_paths.get(previous_value, previous_value)
            if key not in ("output", "resume_from", "resume_path_map", "code_commit") and previous_value != value:
                raise ValueError(f"Resume argument differs from original run: {key}")
        if previous_run["support_ids"] != list(dataset.support_ids):
            raise ValueError("Resume support order differs from original run")
        source = load_pretrained(model, resume / "last.pt", "model", model_args)
        if (source["stage"] != args.stage or source["train_dp"] != args.train_dp
                or source.get("pair_error_reduction", "mean") != args.pair_error_reduction
                or source.get("router_loss_weight", 1.) != args.router_loss_weight
                or source.get("pair_alignment_weight", 1.) != args.pair_alignment_weight):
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
    if args.prototype_mode == "paired_shape":
        training_loss = PairedShapeTrainingLoss(model, args.router_loss_weight, args.pair_alignment_weight)
    else:
        training_loss = PairedTrainingLoss(model, args.stage, train_features=args.train_dp,
                                          pair_error_reduction=args.pair_error_reduction,
                                          router_loss_weight=args.router_loss_weight)
    if world_size > 1:
        training_loss = DistributedDataParallel(training_loss, device_ids=[torch.cuda.current_device()],
                                                broadcast_buffers=False, find_unused_parameters=True)
    supervision = {None: "fixed_source_shape_labels_and_paired_geometry",
                   "b1": "fixed_source_labels_adaptive_geometry",
                   "b2": "paired_error_posterior", "b3": "paired_error_posterior_reallocated",
                   "b4": "fixed_source_labels_adaptive_geometry_reallocated"}[args.shape_adaptation]
    output = Path(args.output)
    if primary:
        output.mkdir(parents=True, exist_ok=False)
        publish(model_args, output / "model_args.json", is_json=True)
        record_source_snapshot(output, args.code_commit)
        publish({**vars(args), "support_ids": list(dataset.support_ids), "reviewed_pairs": len(dataset.pairs),
                 "source_samples": len({p["car_sample_id"] for p in dataset.pairs}),
                 "precision": "fp32", "initialization_weights": "ema_state_dict",
                 "prototype_supervision": supervision if args.prototype_mode == "paired_shape" else "error_posterior",
                 "validation_domain": "dog" if args.prototype_mode == "paired_shape" else None,
                 "model_mode": "eval", "updates_per_epoch": math.ceil(len(dataset.support_ids) / args.global_dog_batch),
                 "world_size": world_size,
                 "validation_selection": VALIDATION_SELECTION if args.stage in ("router", "joint") else None,
                 **({"shape_variant": args.shape_variant} if args.prototype_mode == "paired_shape" else {}),
                 **({"shape_variant_settings": shape_variant_settings}
                    if args.prototype_mode == "paired_shape" else {}),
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
                "router_loss_weight": args.router_loss_weight,
                "pair_alignment_weight": args.pair_alignment_weight,
                "shape_variant": args.shape_variant,
                "shape_variant_settings": (shape_variant_settings
                                            if args.prototype_mode == "paired_shape" else {}),
                "shape_source_checkpoint": args.shape_source_checkpoint,
                "initialization_checkpoint": args.checkpoint, "template_checkpoint": args.template_checkpoint}

    verify_unchanged()
    if resume and primary:
        if reallocate and resume_epoch >= 11:
            shutil.copy2(resume / "reallocation.json", output / "reallocation.json")
        for name in ("initial.pt", "last.pt"):
            shutil.copy2(resume / name, output / name)
        for epoch in range(1, resume_epoch + 1):
            shutil.copy2(resume / f"pairs_epoch_{epoch}.json", output / f"pairs_epoch_{epoch}.json")
    elif primary:
        publish(checkpoint(0, 0), output / "initial.pt")
    selection = OpenLoopSelection(args.min_epochs, args.early_stop_patience)
    validation_history = []
    stop_reason = "max_epochs"
    if resume:
        validation_history = previous_metrics["validation_history"]
        expected_epochs = (list(range(args.validation_every_epochs, previous_metrics["epoch"] + 1,
                                      args.validation_every_epochs)) if args.stage in ("router", "joint") else [])
        if [row["epoch"] for row in validation_history] != expected_epochs:
            raise ValueError("Resume open-loop validation history is incomplete")
        for row in validation_history:
            _, stop = selection.update(row["epoch"], float(row["score"]))
            if stop:
                stop_reason = "validation_patience"
            if primary:
                shutil.copy2(resume / f"validation_epoch_{row['epoch']}.json",
                             output / f"validation_epoch_{row['epoch']}.json")
        if selection.best != previous_metrics["best"]:
            raise ValueError("Resume validation selection differs from saved metrics")
        if selection.best is not None:
            best = torch.load(resume / "validation_best.pt", map_location="cpu")
            if best["epoch"] != selection.best["epoch"] or best["selection"] != VALIDATION_SELECTION:
                raise ValueError("Resume best checkpoint differs from validation history")
            if primary:
                shutil.copy2(resume / "validation_best.pt", output / "validation_best.pt")
        metrics = previous_metrics
        if primary:
            publish(metrics, output / "metrics.json", is_json=True)
    if args.stage in ("router", "joint") and primary:
        validation_tasks = [json.loads(line) for line in Path(args.val_task_manifest).read_text().splitlines()
                            if line.strip()]
        if Counter(row["scenario_id"] for row in validation_tasks) != Counter(TASK_COUNTS["val"]):
            raise ValueError("Manifest does not contain the frozen validation task population")
        validation_dataset = NuPlanPrototypeDataset(args.val_data_root, args.val_manifest, config)
        validation_indices, validation_identities = load_open_loop_tasks(
            validation_dataset, validation_tasks, require_complete=True)
        if resume:
            shutil.copy2(resume / "zero_shot.json", output / "zero_shot.json")
        else:
            publish({"status": "epoch0_open_loop", "epoch": 0, "updates": 0},
                    output / "metrics.json", is_json=True)
            rows, summary, _ = evaluate_open_loop_model(
                model, config, validation_dataset, validation_indices, validation_identities)
            metrics = summary["all_valid_horizons"]
            publish({"epoch": 0, "metrics": metrics, "samples": rows}, output / "zero_shot.json", is_json=True)
    if world_size > 1:
        dist.barrier()

    def sample_batch_pair(pair):
        dog_horizon, car_horizon = pair["comparison_horizons"]
        car = reviewed_prefix(sample_batch(dataset, pair["car_sample_id"], config, "cuda"), car_horizon)
        dog = reviewed_prefix(sample_batch(dataset, pair["dog_sample_id"], config, "cuda"), dog_horizon)
        return car, dog

    pending_epoch = resume_epoch if resume and previous_metrics["epoch"] < resume_epoch else None
    first_epoch = pending_epoch if pending_epoch is not None else resume_epoch + 1
    epoch = resume_epoch
    for epoch in range(first_epoch, args.epochs + 1) if stop_reason != "validation_patience" else ():
        model.eval()
        dogs = [] if epoch == pending_epoch else list(dataset.support_ids)
        if epoch != pending_epoch:
            order_rng.shuffle(dogs)
        pair_rows = []
        weighted_loss = 0.
        weighted_reconstruction_loss = 0.
        weighted_router_loss = 0.
        weighted_alignment_loss = 0.
        weighted_router_accuracy = 0.
        weighted_shape_auxiliary = {}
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
        if reallocate and epoch == 11 and epoch != pending_epoch:
            groups = ((dog_id, ((*sample_batch_pair(p), n) for p, n in zip(pairs, noises)))
                      for dog_id, pairs, noises in epoch_batches)
            source_count = load_shape_prototypes(args.shape_prototypes)["source_count"]
            change = reallocate_shape(model, optimizer, groups, args.reallocation_shapes, source_count)
            publish(change, output / "reallocation.json", is_json=True)
        for start in range(0, len(epoch_batches), args.global_dog_batch):
            group = epoch_batches[start:start + args.global_dog_batch]
            active = rank < len(group)
            local = group if world_size == 1 else [group[rank if active else 0]]
            local_pairs = [(dog_id, pair, noises, len(pairs)) for dog_id, pairs, pair_noises in local
                           for pair, noises in zip(pairs, pair_noises)]
            local_rows = []
            optimizer.zero_grad(set_to_none=True)
            for pair_index, (dog_id, pair, noises, pair_count) in enumerate(local_pairs):
                car, dog = sample_batch_pair(pair)
                if args.prototype_mode == "paired_shape":
                    final_microstep = pair_index == len(local_pairs) - 1
                    context = (training_loss.no_sync() if world_size > 1 and not final_microstep
                               else nullcontext())
                    with context:
                        loss, details = training_loss(car, dog, noises)
                        scale = world_size / len(group) if active else 0.
                        (loss * scale / pair_count).backward()
                    row = {"record_id": pair["record_id"], "dog_sample_id": dog_id,
                           "car_sample_id": pair["car_sample_id"],
                           "top1_agreement": details["top1_agreement"]}
                    for name, value in details.items():
                        if name != "top1_agreement":
                            row[name] = value.cpu().tolist()
                    row["router_accuracy"] = (
                        int(details["car_probabilities"].argmax() == details["car_shape_id"])
                        + int(details["dog_probabilities"].argmax() == details["dog_shape_id"])) / 2
                    if active:
                        local_rows.append(row)
                    continue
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
                          if args.stage in ("templates", "joint") else [None])
                for chunk_index, chunk_start in enumerate(chunks):
                    final_microstep = pair_index == len(local_pairs) - 1 and chunk_index == len(chunks) - 1
                    context = (training_loss.no_sync() if world_size > 1 and not final_microstep
                               else nullcontext())
                    ids = (torch.arange(chunk_start, min(chunk_start + args.chunk_size, args.prototype_count),
                                        device="cuda") if chunk_start is not None else None)
                    with context:
                        joint_options = ({"include_router": chunk_index == len(chunks) - 1}
                                         if args.stage == "joint" else {})
                        loss, agreement = training_loss(car, dog, noises, posterior, ids, **joint_options)
                        scale = world_size / len(group) if active else 0.
                        (loss * scale / pair_count).backward()
                    if args.stage == "router":
                        row.update(router_loss=loss.detach().item(), top1_agreement=agreement)
                    elif args.stage == "joint" and agreement is not None:
                        row.update(router_loss=agreement["router_loss"].item(),
                                   top1_agreement=agreement["top1_agreement"])
                        row["joint_loss"] = reconstruction + args.router_loss_weight * row["router_loss"]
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
            loss_key = {"templates": "pair_reconstruction", "router": "router_loss", "joint": "joint_loss"}[args.stage]
            weighted_loss += row[loss_key] / pair_count / len(dataset.support_ids)
            if args.stage == "joint":
                weighted_reconstruction_loss += row["pair_reconstruction"] / pair_count / len(dataset.support_ids)
                weighted_router_loss += row["router_loss"] / pair_count / len(dataset.support_ids)
            if args.prototype_mode == "paired_shape":
                probabilities = (torch.tensor(row["car_probabilities"], device="cuda")
                                 + torch.tensor(row["dog_probabilities"], device="cuda")) / 2
                usage += probabilities / pair_count / len(dataset.support_ids)
                weighted_alignment_loss += row["pair_alignment"] / pair_count / len(dataset.support_ids)
                weighted_router_accuracy += row["router_accuracy"] / pair_count / len(dataset.support_ids)
                if args.shape_variant != "baseline":
                    from engine.dp_prototype_training import SHAPE_AUXILIARY_METRICS
                    for name in ("auxiliary_loss",) + SHAPE_AUXILIARY_METRICS[args.shape_variant]:
                        weighted_shape_auxiliary[name] = (weighted_shape_auxiliary.get(name, 0.)
                                                           + row[name] / pair_count / len(dataset.support_ids))
            else:
                usage += torch.tensor(row["posterior"], device="cuda") / pair_count / len(dataset.support_ids)
        verify_unchanged()
        if primary:
            saved = checkpoint(epoch, updates)
            saved["optimizer"] = optimizer.state_dict()
            publish(saved, output / "last.pt")
            publish(pair_rows, output / f"pairs_epoch_{epoch}.json", is_json=True)
        if args.stage in ("router", "joint") and epoch % args.validation_every_epochs == 0:
            metrics = None
            if primary:
                publish({"status": "open_loop_validation", "stage": args.stage, "epoch": epoch, "updates": updates},
                        output / "progress.json", is_json=True)
                rows, summary, _ = evaluate_open_loop_model(
                    model, config, validation_dataset, validation_indices, validation_identities)
                metrics = summary["all_valid_horizons"]
                publish(rows, output / f"validation_epoch_{epoch}.json", is_json=True)
            if world_size > 1:
                shared = [metrics]
                dist.broadcast_object_list(shared, src=0)
                metrics = shared[0]
            improved, stop = selection.update(epoch, float(metrics["score"]))
            validation_history.append({"epoch": epoch, "updates": updates, **metrics})
            if improved and primary:
                best = checkpoint(epoch, updates)
                best.update(validation_metrics=metrics, selection=VALIDATION_SELECTION)
                publish(best, output / "validation_best.pt")
            if stop:
                stop_reason = "validation_patience"
        with torch.no_grad():
            centers = model.template_states(torch.arange(args.prototype_count, device="cuda"))
        metrics = {"status": "running", "stage": args.stage, "epoch": epoch, "updates": updates,
                   "pairs_this_epoch": len(pair_rows), "weighted_loss": weighted_loss,
                   "best": selection.best, "validation_history": validation_history,
                   "prototype_usage": usage.cpu().tolist(),
                   "template_std": centers.std().item(),
                   "mean_template_distance": torch.pdist(centers.flatten(1)).mean().item(),
                   "frozen_dp_verified": not args.train_dp, "unchanged_parameters_verified": True,
                   "train_dp": args.train_dp, "stop_reason": stop_reason}
        if args.stage == "joint":
            metrics.update(weighted_reconstruction_loss=weighted_reconstruction_loss,
                           weighted_router_loss=weighted_router_loss,
                           weighted_total_loss=weighted_loss, router_loss_weight=args.router_loss_weight)
        if args.prototype_mode == "paired_shape":
            metrics.update(weighted_pair_alignment=weighted_alignment_loss,
                           weighted_router_accuracy=weighted_router_accuracy,
                           pair_alignment_weight=args.pair_alignment_weight,
                           prototype_supervision=supervision)
            if args.shape_variant != "baseline":
                metrics.update(weighted_shape_auxiliary)
        if primary:
            publish(metrics, output / "metrics.json", is_json=True)
            log_keys = ["epoch", "updates", "weighted_loss", "best"]
            if args.stage == "joint":
                log_keys += ["weighted_reconstruction_loss", "weighted_router_loss", "weighted_total_loss"]
            print(json.dumps({key: metrics[key] for key in log_keys}), flush=True)
        if stop_reason == "validation_patience":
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
