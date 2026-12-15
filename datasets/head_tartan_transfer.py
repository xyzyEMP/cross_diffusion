from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from datasets.paired_transfer_dataset import PairedTransferDataset, SUPPORT_HORIZONS


def _validate_config(config):
    expected = {
        "future_len": 80,
        "lane_len": 20,
        "route_len": 20,
        "lane_state_dim": 12,
        "route_state_dim": 12,
    }
    for key, value in expected.items():
        if getattr(config, key, None) != value:
            raise ValueError(f"Transfer conversion requires {key}={value}, got {getattr(config, key, None)}")


def corridor_inputs(point_position, point_vector, config):
    """Map cached head-tartan corridor geometry to raw HDP inputs as NumPy arrays."""
    _validate_config(config)
    positions = np.asarray(point_position, dtype=np.float32)
    vectors = np.asarray(point_vector, dtype=np.float32)
    if positions.ndim != 4 or positions.shape[1:] != (3, 20, 2):
        raise ValueError("map.point_position must have shape [N,3,20,2]")
    if vectors.shape != positions.shape:
        raise ValueError("map.point_vector shape differs from map.point_position")
    if not np.isfinite(positions).all() or not np.isfinite(vectors).all():
        raise ValueError("corridor arrays contain non-finite values")

    capacity = min(config.lane_num, config.route_num)
    if len(positions) > capacity:
        raise ValueError(f"Corridor has {len(positions)} segments, model capacity is {capacity}")
    corridor = np.zeros((len(positions), 20, 12), dtype=np.float32)
    corridor[..., :2] = positions[:, 0]
    corridor[..., 2:4] = vectors[:, 0]
    corridor[..., 4:6] = positions[:, 1] - positions[:, 0]
    corridor[..., 6:8] = positions[:, 2] - positions[:, 0]
    corridor[..., 11] = 1

    lanes = np.zeros((config.lane_num, 20, 12), dtype=np.float32)
    route_lanes = np.zeros((config.route_num, 20, 12), dtype=np.float32)
    lanes[:len(corridor)] = corridor
    route_lanes[:len(corridor)] = corridor
    return {
        "ego_current_state": np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        "neighbor_agents_past": np.zeros(
            (config.agent_num, config.time_len, config.agent_state_dim), dtype=np.float32),
        "static_objects": np.zeros(
            (config.static_objects_num, config.static_objects_state_dim), dtype=np.float32),
        "lanes": lanes,
        "lanes_speed_limit": np.zeros((config.lane_num, 1), dtype=np.float32),
        "lanes_has_speed_limit": np.zeros((config.lane_num, 1), dtype=np.bool_),
        "route_lanes": route_lanes,
        "route_lanes_speed_limit": np.zeros((config.route_num, 1), dtype=np.float32),
        "route_lanes_has_speed_limit": np.zeros((config.route_num, 1), dtype=np.bool_),
    }


def corridor_goal(route_lanes):
    """Local XY at 8 m along an ordered head-tartan corridor, or its endpoint."""
    return corridor_points(route_lanes, 1)[:, 0]


def corridor_points(route_lanes, num_points):
    """Equal arc-length samples on the first 8 m of an ordered corridor."""
    if type(num_points) is not int or num_points < 1:
        raise ValueError("num_points must be a positive integer")
    segments = route_lanes.flatten(1, 2)
    vectors = segments[..., 2:4]
    lengths = vectors.norm(dim=-1)
    arc = lengths.cumsum(-1)
    valid = lengths > 0
    if not torch.isfinite(segments[..., :4]).all() or not valid.any(-1).all():
        raise ValueError("Goal scoring requires a finite, nonempty navigation corridor")
    distance = arc.masked_fill(~valid, 0.).amax(-1).clamp(max=8.)
    phase = torch.arange(1, num_points + 1, device=arc.device, dtype=arc.dtype) / num_points
    query = distance[:, None] * phase
    index = (valid[:, None] & (arc[:, None] >= query[..., None])).long().argmax(-1)
    batch = torch.arange(len(arc), device=arc.device)[:, None]
    fraction = 1. - (arc[batch, index] - query) / lengths[batch, index]
    return segments[batch, index, :2] + fraction[..., None] * vectors[batch, index]


def convert_npz_arrays(arrays, config, sample_id, support_horizon=None):
    """Convert one head-tartan corridor cache row to raw HDP features."""
    inputs = corridor_inputs(arrays["map.point_position"], arrays["map.point_vector"], config)

    target = np.asarray(arrays["target"], dtype=np.float32)
    if target.ndim != 2 or target.shape[1] != 4 or not 1 <= len(target):
        raise ValueError(f"{sample_id}: target must have shape [1..80,4]")
    if not np.isfinite(target).all():
        raise ValueError(f"{sample_id}: target contains non-finite values")
    if support_horizon is not None:
        if len(target) < support_horizon:
            raise ValueError(f"{sample_id}: target has fewer than {support_horizon} support points")
        target = target[:support_horizon]
    elif len(target) > 80:
        raise ValueError(f"{sample_id}: source target exceeds 80 points; refusing to clip")

    trajectory = np.zeros((80, 4), dtype=np.float32)
    trajectory[:len(target)] = target
    valid_mask = np.zeros(80, dtype=np.bool_)
    valid_mask[:len(target)] = True
    task_frame_yaw = np.asarray(arrays["task_frame_yaw"], dtype=np.float32)
    if task_frame_yaw.shape != () or not np.isfinite(task_frame_yaw):
        raise ValueError(f"{sample_id}: task_frame_yaw must be a finite scalar")
    return {
        "inputs": inputs,
        "trajectory": trajectory,
        "valid_mask": valid_mask,
        "task_frame_yaw": np.float32(task_frame_yaw),
    }


class FiveShotDogDataset:
    """Fixed five-dog support loaded directly from individual NPZ files."""

    def __init__(self, root, config):
        self.root = Path(root)
        self.support_ids = tuple(SUPPORT_HORIZONS)
        self.samples = {}
        for sample_id, horizon in SUPPORT_HORIZONS.items():
            path = self.root / f"{sample_id}.npz"
            with np.load(path, allow_pickle=False) as archive:
                converted = convert_npz_arrays(archive, config, sample_id, horizon)
            inputs = {key: torch.from_numpy(value) for key, value in converted["inputs"].items()}
            trajectory = torch.from_numpy(converted["trajectory"])
            valid_mask = torch.from_numpy(converted["valid_mask"])
            if valid_mask.dtype != torch.bool or tuple(valid_mask.shape) != (80,):
                raise ValueError(f"{sample_id}: valid_mask must be bool [80]")
            if not torch.equal(valid_mask, torch.arange(80) < horizon):
                raise ValueError(f"{sample_id}: valid_mask must be a contiguous prefix of length {horizon}")
            if not torch.isfinite(trajectory).all() or any(not torch.isfinite(value).all() for value in inputs.values()):
                raise ValueError(f"{sample_id}: converted sample contains non-finite values")
            self.samples[sample_id] = (inputs, trajectory, valid_mask)

    def get_sample(self, sample_id):
        return self.samples[sample_id]

    def sample_epoch(self, rng: random.Random):
        sample_ids = list(self.support_ids)
        rng.shuffle(sample_ids)
        return [{"dog_sample_id": sample_id} for sample_id in sample_ids]


def _read_jsonl(path):
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number} must contain a JSON object")
                rows.append(row)
    return rows


def _selected_records(root, pairs, single_tasks):
    active = [pair for pair in pairs if pair.get("consistency_eligible") is True]
    if len(active) != 86:
        raise ValueError(f"Expected 86 reviewed eligible pairs, got {len(active)}")
    counts = {sample_id: 0 for sample_id in SUPPORT_HORIZONS}
    car_ids = set()
    for pair in active:
        dog_id = pair.get("dog_sample_id")
        car_id = pair.get("car_sample_id")
        if dog_id not in counts or not isinstance(car_id, str) or not car_id.startswith("car_"):
            raise ValueError(f"Reviewed pair {pair.get('record_id')} has invalid dog/car sample IDs")
        counts[dog_id] += 1
        car_ids.add(car_id)
    expected_counts = {"dog_000431": 45, "dog_000433": 20, "dog_000446": 10,
                       "dog_000466": 9, "dog_000467": 2}
    if counts != expected_counts or len(car_ids) != 68:
        raise ValueError(f"Reviewed pair support counts or unique car count differ: {counts}, {len(car_ids)}")

    records = {}
    for row in single_tasks:
        sample_id = row.get("sample_id")
        if sample_id in records:
            raise ValueError(f"Duplicate single-task sample_id: {sample_id}")
        records[sample_id] = row
    selected_ids = list(SUPPORT_HORIZONS) + sorted(car_ids)
    selected = []
    root = Path(root).resolve()
    cache_root = (root / "cache").resolve()
    for sample_id in selected_ids:
        if sample_id not in records:
            raise ValueError(f"single_tasks.jsonl lacks selected sample {sample_id}")
        row = records[sample_id]
        if row.get("status") != "ok" or row.get("cache_status") != "ok":
            raise ValueError(f"Selected sample {sample_id} is not marked cache_status=ok")
        if row.get("platform") != ("dog" if sample_id in SUPPORT_HORIZONS else "car"):
            raise ValueError(f"Selected sample {sample_id} has an unexpected platform")
        if not isinstance(row.get("cache"), str) or not row["cache"]:
            raise ValueError(f"Selected sample {sample_id} lacks a relative cache path")
        relative = Path(row["cache"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "cache":
            raise ValueError(f"Selected sample {sample_id} cache path must be relative to reviewed-data")
        cache_path = (root / relative).resolve()
        if not cache_path.is_relative_to(cache_root):
            raise ValueError(f"Selected sample {sample_id} cache path escapes the linked cache directory")
        selected.append((sample_id, cache_path))
    return selected, sorted(car_ids)


def prepare_transfer_cache(reviewed_data, args_path, output):
    """Prepare and validate one immutable HDP cache from reviewed head-tartan inputs."""
    from utils.config import Config

    root = Path(reviewed_data).resolve()
    pairs_path = root / "pairs.jsonl"
    single_tasks_path = root / "single_tasks.jsonl"
    args_path = Path(args_path).resolve()
    pairs = _read_jsonl(pairs_path)
    single_tasks = _read_jsonl(single_tasks_path)
    selected, car_ids = _selected_records(root, pairs, single_tasks)
    config = Config(str(args_path), None)
    _validate_config(config)

    samples = []
    cache_paths = {}
    for sample_id, cache_path in selected:
        horizon = SUPPORT_HORIZONS[sample_id] if sample_id in SUPPORT_HORIZONS else None
        with np.load(cache_path, allow_pickle=False) as archive:
            converted = convert_npz_arrays(archive, config, sample_id, horizon)
        samples.append(converted)
        cache_paths[sample_id] = str(cache_path)

    inputs = {
        key: torch.stack([torch.from_numpy(sample["inputs"][key]) for sample in samples])
        for key in samples[0]["inputs"]
    }
    cache = {
        "sample_ids": [sample_id for sample_id, _ in selected],
        "inputs": inputs,
        "trajectory": torch.stack([torch.from_numpy(sample["trajectory"]) for sample in samples]),
        "valid_mask": torch.stack([torch.from_numpy(sample["valid_mask"]) for sample in samples]),
        "task_frame_yaw": torch.tensor([sample["task_frame_yaw"] for sample in samples]),
    }

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cache_path = output / "cache.pt"
    torch.save(cache, cache_path)
    dataset = PairedTransferDataset(cache_path, pairs_path, config)
    preparation = {
        "status": "prepared",
        "method": "head_tartan_corridor",
        "reviewed_data": str(root),
        "pairs_path": str(pairs_path),
        "single_tasks_path": str(single_tasks_path),
        "args_path": str(args_path),
        "cache": "cache.pt",
        "sample_ids": cache["sample_ids"],
        "support_horizons": SUPPORT_HORIZONS,
        "car_sample_ids": car_ids,
        "reviewed_pair_ids": [pair["record_id"] for pair in dataset.pairs],
        "cache_paths": cache_paths,
        "corridor_conversion": "head_tartan Adapter.input_features, map point_position/vector",
    }
    (output / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
    return preparation
