"""Evaluate DP trajectories on the frozen Tartan test NPZ windows."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from datasets.nuplan_prototype import NuPlanPrototypeDataset
from engine.training_utils import publish
from scripts.evaluate_transfer import load_navigation_planner
from utils.config import Config


def trajectory_errors(prediction_xy, target_xy, valid_mask):
    prediction_xy, target_xy, valid_mask = map(np.asarray, (prediction_xy, target_xy, valid_mask))
    if (prediction_xy.ndim != 2 or prediction_xy.shape[1] != 2
            or target_xy.shape != prediction_xy.shape
            or valid_mask.shape != prediction_xy.shape[:1] or valid_mask.dtype != np.bool_):
        raise ValueError("Require matching [T,2] XY trajectories and a [T] boolean mask")
    if not valid_mask.any() or not np.isfinite(prediction_xy).all() or not np.isfinite(target_xy).all():
        raise ValueError("Require finite trajectories and at least one valid frame")
    errors = np.linalg.norm(prediction_xy.astype(np.float64) - target_xy.astype(np.float64), axis=-1)
    return {"valid_frames": int(valid_mask.sum()), "ade_m": float(errors[valid_mask].mean()),
            "fde_m": float(errors[np.flatnonzero(valid_mask)[-1]])}


def summarize_rows(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty evaluation")
    return {"count": len(rows), "ade_m": float(np.mean([row["ade_m"] for row in rows])),
            "fde_m": float(np.mean([row["fde_m"] for row in rows]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--args", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-weights", choices=("model", "ema_state_dict"), required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--test-manifest", required=True, help="Original frozen navigation tasks, in their original order")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sampling-mode", choices=("dpm", "direct", "legacy"),
                        help="Override checkpoint sampling: dpm=10 calls, direct=1, legacy=10+1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model_args = json.loads(Path(args.args).read_text())
    config = Config(args.args, None)
    config.device = args.device
    if args.sampling_mode is not None:
        config.dp_sampling_mode = args.sampling_mode
    if config.planner not in ("dp", "dp_prototype"):
        parser.error("This evaluator supports DP and DP noise-template prototypes")
    dataset = NuPlanPrototypeDataset(args.data_root, args.manifest, config)
    tasks = [json.loads(line) for line in Path(args.test_manifest).read_text().splitlines() if line.strip()]
    indices = {row["sample_id"]: index for index, row in enumerate(tasks)}
    if len(indices) != len(tasks):
        raise ValueError("Duplicate task IDs in the frozen test manifest")
    identities = [Path(entry.decode()).name.removeprefix("ModularNeighborhood_").removesuffix(".npz")
                  for entry in dataset.files]
    if len(set(identities)) != len(identities) or not set(identities).issubset(indices):
        raise ValueError("NPZ identities must be unique and belong to the original test tasks")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_epoch = metadata.get("epoch")
    del metadata
    model = load_navigation_planner(config, model_args, args.checkpoint, args.checkpoint_weights)
    if any(parameter.is_floating_point() and parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("Open-loop evaluation requires FP32 model parameters")
    record = {**vars(args), "status": "running", "planner": config.planner,
              "sampling_mode": getattr(config, "dp_sampling_mode", "legacy"),
              "checkpoint_epoch": checkpoint_epoch, "model_args": model_args,
              "precision": "float32", "torch_version": torch.__version__, "threads": 2,
              "seed_rule": "10000 + original_test_task_index * 100",
              "requested_task_count": len(tasks), "npz_window_count": len(dataset),
              "missing_npz_task_ids": sorted(set(indices) - set(identities)),
              "nominal_dt_s": 0.1, "aggregation": "equal window weight",
              "fde_definition": "last valid frame of each window",
              "source": str(Path(__file__).resolve().parents[1])}
    publish(record, output / "run.json", is_json=True)
    rows, predictions, targets, masks = [], [], [], []
    started = time.perf_counter()
    for index in range(len(dataset)):
        inputs, target, mask, identity = dataset[index]
        sample_id = identities[index]
        seed = 10000 + indices[sample_id] * 100
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if args.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        inputs = config.observation_normalizer({key: value.unsqueeze(0).to(args.device)
                                                for key, value in inputs.items()})
        with torch.no_grad():
            _, result = model(inputs)
        prediction = result["prediction"][0, 0, :, :2].detach().cpu().numpy()
        truth, valid = target[:, :2].numpy(), mask.numpy()
        row = {"sample_id": sample_id, "npz": identity, "original_task_index": indices[sample_id],
               "seed": seed, **trajectory_errors(prediction, truth, valid)}
        rows.append(row)
        predictions.append(prediction)
        targets.append(truth)
        masks.append(valid)
        if (index + 1) % 50 == 0 or index + 1 == len(dataset):
            progress = {"completed": index + 1, "total": len(dataset),
                        "elapsed_s": time.perf_counter() - started}
            publish(progress, output / "progress.json", is_json=True)
            print(json.dumps(progress), flush=True)
    np.savez_compressed(output / "predictions.npz", prediction=np.stack(predictions),
                        target=np.stack(targets), mask=np.stack(masks), sample_id=np.asarray(identities))
    publish(rows, output / "per_sample.json", is_json=True)
    full_rows = [row for row in rows if row["valid_frames"] == 80]
    summary = {"all_valid_horizons": summarize_rows(rows),
               "full_80_frames": summarize_rows(full_rows),
               "valid_frame_counts": dict(sorted(Counter(row["valid_frames"] for row in rows).items())),
               "valid_frame_total": sum(row["valid_frames"] for row in rows),
               "elapsed_s": time.perf_counter() - started}
    publish(summary, output / "summary.json", is_json=True)
    record["status"] = "complete"
    publish(record, output / "run.json", is_json=True)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
