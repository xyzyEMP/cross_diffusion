import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from datasets.head_tartan_transfer import corridor_points
from datasets.nuplan_prototype import NuPlanPrototypeDataset
from evaluation.native_navigation import NavigationMap
from scripts.evaluate_open_loop import evaluate_open_loop_model, load_open_loop_tasks
from scripts.evaluate_transfer import evaluate_native, load_native_tasks, validate_native_map

DATA = Path("/tj-share/tartanground/NPZ")
TASKS = Path("/tj-share/ziyi.yang/head_tartan_causal/data/20261117T144252Z_manual_pairs")
SCENES = "/zeron-vepfs/tjqc/minjing.yang/head-tartan/runs/conversion/runs/20261113_full/dataset"
MAP = "/zeron-vepfs/tjqc/minjing.yang/head-tartan/maps/traversability_01m_v6_clearance"


def _features(inputs):
    return inputs["lanes"], corridor_points(inputs["route_lanes"], 4)


ARGS = Path(__file__).resolve().parents[1] / "checkpoints/args.json"
CONFIG = SimpleNamespace(**json.loads(ARGS.read_text()))
CONFIG.observation_normalizer = _features


def _windows(split):
    root = DATA / split
    return NuPlanPrototypeDataset(root, root / "manifest.json", CONFIG)


def support():
    for inputs, target, mask, _ in _windows("5shot"):
        lanes, route = _features({k: v[None] for k, v in inputs.items()})
        yield lanes, route, target[None, :, :2], mask[None]


class _Planner(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.train(model.training)

    def forward(self, inputs):
        xy = self.model(*inputs)
        if xy.shape != (1, 80, 2) or not torch.isfinite(xy).all():
            raise ValueError("Expected finite local XY predictions of shape [1, 80, 2]")
        return {}, {"prediction": xy[:, None]}


def evaluate(model, split, output):
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = load_native_tasks(TASKS / f"{split}_tasks.jsonl", SCENES, split)
    navigation = NavigationMap(MAP)
    validate_native_map(navigation)
    planner = _Planner(model)
    val = split == "val"
    rows, scores = evaluate_native(planner, CONFIG, records, navigation, [11 if val else 10000],
                                   require_complete=val, action_distance_m=None, replan_steps=2)
    (output / "per_task.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    if not val:
        windows = _windows("test")
        indices, ids = load_open_loop_tasks(windows, records)
        valid = {r["sample_id"] for r in rows if r["included_in_denominator"]}
        if len(ids) != 556 or set(ids) != valid:
            raise ValueError("Test coverage differs from the 556 frozen windows")
        samples, summary, arrays = evaluate_open_loop_model(planner, CONFIG, windows, indices, ids)
        (output / "per_sample.json").write_text(json.dumps(samples, indent=2, allow_nan=False))
        np.savez_compressed(output / "predictions.npz", **arrays)
        metrics = summary["all_valid_horizons"]
        scores.update(ade_m=metrics["ade_m"], fde_m=metrics["fde_m"])
    scores["tasks_requested"] = len(records)
    scores["successes"] = sum(r["success"] for r in rows if r["included_in_denominator"])
    (output / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    return scores
