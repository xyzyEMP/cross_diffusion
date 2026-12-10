"""Diagnostic closed-loop replay of frozen TartanGround ground-truth tracks."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from evaluation.metrics_navigation import aggregate, path_length
from evaluation.native_navigation import NavigationMap
from scripts.evaluate import MAX_ACTIONS, ACTION_DISTANCE_M, SUCCESS_DISTANCE_M
from scripts.evaluate_transfer import load_native_tasks, native_rollout, validate_native_map


def _task_row(record, result, split):
    path = np.asarray(record["ground_truth_xy_nwu"], dtype=float)
    result = dict(result)
    result["mean_ground_truth_path_generation_s"] = result.pop("mean_inference_s")
    return {
        **result,
        "split": split,
        "scenario_id": record["scenario_id"],
        "current_step": record["current_step"],
        "end_source_frame": record["end_source_frame"],
        "start_xy_nwu": np.asarray(record["start_xy_nwu"], dtype=float).tolist(),
        "goal_xy_nwu": np.asarray(record["goal_xy_nwu"], dtype=float).tolist(),
        "ground_truth_points": int(len(path)),
        "ground_truth_source_path_length_m": path_length(path),
    }


def _summarize(rows):
    included = [row for row in rows if row["included_in_denominator"]]
    failures = [row for row in rows if not row["included_in_denominator"]]
    metrics = aggregate(included) if included else None
    requested = len(rows)
    return {
        "status": "complete" if not failures else "incomplete_inputs",
        "tasks_requested": requested,
        "tasks_evaluated": len(included),
        "coverage": len(included) / requested if requested else 0.0,
        "metrics_scope": "full" if not failures else "available_subset",
        "input_failure_count": len(failures),
        "collision_count": sum(row["collision"] for row in rows),
        "input_failures": [{"sample_id": row["sample_id"], "reason": row["input_failure"]}
                           for row in failures],
        "termination_reasons": dict(Counter(row["termination_reason"] for row in rows)),
        "observed_success_over_requested": (
            sum(row["success"] for row in rows) / requested if requested else 0.0),
        "metrics_over_included_tasks": metrics,
        "action_count_total": sum(row["actions"] for row in rows),
        "mean_actions_per_requested_task": (
            float(np.mean([row["actions"] for row in rows])) if rows else 0.0),
        "mean_executed_path_length_m": (
            float(np.mean([row["path_length_m"] for row in included])) if included else None),
        "mean_shortest_path_m": (
            float(np.mean([row["shortest_path_m"] for row in included
                           if row["shortest_path_m"] is not None]))
            if any(row["shortest_path_m"] is not None for row in included) else None),
        "mean_ground_truth_source_path_length_m": (
            float(np.mean([row["ground_truth_source_path_length_m"] for row in rows])) if rows else None),
    }


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--args", required=True)
    parser.add_argument("--scenario-root", required=True)
    parser.add_argument("--map-root", required=True)
    parser.add_argument("--support-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    from utils.config import Config

    config = Config(args.args, None)
    config.device = "cpu"
    navigation = NavigationMap(args.map_root)
    validate_native_map(navigation)
    splits = {
        "support": load_native_tasks(args.support_manifest, args.scenario_root, "support",
                                     with_ground_truth=True),
        "val": load_native_tasks(args.val_manifest, args.scenario_root, "val",
                                 with_ground_truth=True),
        "test": load_native_tasks(args.test_manifest, args.scenario_root, "test",
                                  with_ground_truth=True),
    }
    sources = {
        "args": str(Path(args.args).resolve()),
        "scenario_root": str(Path(args.scenario_root).resolve()),
        "map_root": str(Path(args.map_root).resolve()),
        "support_manifest": str(Path(args.support_manifest).resolve()),
        "val_manifest": str(Path(args.val_manifest).resolve()),
        "test_manifest": str(Path(args.test_manifest).resolve()),
        "code_root": str(Path(__file__).resolve().parents[1]),
        "output": str(output.resolve()),
    }
    _write_json(output / "run.json", {
        "status": "running",
        "protocol": "ground_truth_diagnostic_not_model_evaluation",
        "navigation_protocol": {"max_actions": MAX_ACTIONS,
                                "action_distance_m": ACTION_DISTANCE_M,
                                "success_distance_m": SUCCESS_DISTANCE_M,
                                "stop_consumes_action": True},
        "command": sys.argv,
        "sources": sources,
        "device": "cpu",
        "python": sys.version,
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "task_counts_requested": {name: len(records) for name, records in splits.items()},
    })

    summaries = {}
    for split, records in splits.items():
        task_path = output / f"{split}_per_task.jsonl"
        rows = []
        with task_path.open("x") as stream:
            for index, record in enumerate(records):
                result = native_rollout(
                    record, config, None, navigation, index,
                    ground_truth_path=record["ground_truth_xy_nwu"],
                )
                row = _task_row(record, result, split)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
                if (index + 1) % 50 == 0 or index + 1 == len(records):
                    print(f"Ground-truth {split}: {index + 1}/{len(records)} tasks", flush=True)
        summaries[split] = _summarize(rows)
        _write_json(output / f"{split}_summary.json", summaries[split])

    status = ("complete" if all(row["status"] == "complete" for row in summaries.values())
              else "incomplete_inputs")
    _write_json(output / "summary.json", {
        "status": status,
        "protocol": "ground_truth_diagnostic_not_model_evaluation",
        "sources": sources,
        "splits": summaries,
        "tasks_requested": sum(row["tasks_requested"] for row in summaries.values()),
        "tasks_evaluated": sum(row["tasks_evaluated"] for row in summaries.values()),
        "input_failure_count": sum(row["input_failure_count"] for row in summaries.values()),
    })
    run = json.loads((output / "run.json").read_text())
    run["status"] = status
    _write_json(output / "run.json", run)


if __name__ == "__main__":
    main()
