from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import torch


SUPPORT_HORIZONS = {
    "dog_000431": 61,
    "dog_000433": 61,
    "dog_000446": 80,
    "dog_000466": 72,
    "dog_000467": 71,
}
INPUT_KEYS = {
    "ego_current_state",
    "neighbor_agents_past",
    "static_objects",
    "lanes",
    "lanes_speed_limit",
    "lanes_has_speed_limit",
    "route_lanes",
    "route_lanes_speed_limit",
    "route_lanes_has_speed_limit",
}


class PairedTransferDataset:
    """Validated HDP cache and reviewed source pairs for direction alignment."""

    def __init__(self, cache_path, pairs_path, config):
        if config.future_len != 80:
            raise ValueError(f"Paired transfer requires future_len=80, got {config.future_len}")

        self.cache_path = Path(cache_path)
        self.pairs_path = Path(pairs_path)
        self.cache = torch.load(self.cache_path, map_location="cpu")
        self.support_ids = tuple(SUPPORT_HORIZONS)
        self._validate_cache()
        self._index = {sample_id: i for i, sample_id in enumerate(self.cache["sample_ids"])}
        self.pairs = self._load_pairs()
        self.pairs_by_target = {sample_id: [] for sample_id in self.support_ids}
        for pair in self.pairs:
            self.pairs_by_target[pair["dog_sample_id"]].append(pair)

    def _validate_cache(self):
        required = {"sample_ids", "inputs", "trajectory", "valid_mask", "task_frame_yaw"}
        missing = required - self.cache.keys()
        if missing:
            raise ValueError(f"HDP cache is missing fields: {sorted(missing)}")

        sample_ids = self.cache["sample_ids"]
        if not isinstance(sample_ids, list) or not all(isinstance(x, str) and x for x in sample_ids):
            raise ValueError("HDP cache sample_ids must be a list of nonempty strings")
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("HDP cache sample_ids must be unique")
        if not set(SUPPORT_HORIZONS).issubset(sample_ids):
            raise ValueError("HDP cache is missing one or more fixed dog support IDs")
        extra_dogs = sorted(x for x in sample_ids if x.startswith("dog_") and x not in SUPPORT_HORIZONS)
        if extra_dogs:
            raise ValueError(f"HDP cache contains non-support dog IDs: {extra_dogs}")

        count = len(sample_ids)
        inputs = self.cache["inputs"]
        if not isinstance(inputs, dict) or not INPUT_KEYS.issubset(inputs):
            missing_inputs = INPUT_KEYS - set(inputs) if isinstance(inputs, dict) else INPUT_KEYS
            raise ValueError(f"HDP cache inputs are missing fields: {sorted(missing_inputs)}")
        for key, value in inputs.items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] != count:
                raise ValueError(f"HDP cache input {key!r} must be a tensor with first dimension {count}")
            if not torch.isfinite(value).all():
                raise ValueError(f"HDP cache input {key!r} contains non-finite values")

        trajectory = self.cache["trajectory"]
        if (not isinstance(trajectory, torch.Tensor) or not trajectory.is_floating_point()
                or tuple(trajectory.shape) != (count, 80, 4)):
            raise ValueError(f"HDP cache trajectory must be float [N,80,4], got {getattr(trajectory, 'shape', None)}")
        if not torch.isfinite(trajectory).all():
            raise ValueError("HDP cache trajectory contains non-finite values")

        mask = self.cache["valid_mask"]
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (count, 80):
            raise ValueError(f"HDP cache valid_mask must be bool [N,80], got {getattr(mask, 'shape', None)}")
        if (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("HDP cache valid_mask rows must be contiguous true prefixes")

        yaw = self.cache["task_frame_yaw"]
        if (not isinstance(yaw, torch.Tensor) or not yaw.is_floating_point()
                or tuple(yaw.shape) != (count,)):
            raise ValueError(f"HDP cache task_frame_yaw must be float [N], got {getattr(yaw, 'shape', None)}")
        if not torch.isfinite(yaw).all():
            raise ValueError("HDP cache task_frame_yaw contains non-finite values")

        index = {sample_id: i for i, sample_id in enumerate(sample_ids)}
        for sample_id, horizon in SUPPORT_HORIZONS.items():
            expected = torch.arange(80) < horizon
            if not torch.equal(mask[index[sample_id]], expected):
                raise ValueError(f"Support {sample_id} valid_mask must contain exactly {horizon} valid points")

    def _load_pairs(self):
        rows = []
        record_ids = set()
        endpoints = set()
        counts = Counter()
        sample_ids = set(self.cache["sample_ids"])
        with self.pairs_path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                pair = json.loads(line)
                record_id = pair.get("record_id")
                if not isinstance(record_id, str) or not record_id:
                    raise ValueError(f"Pair line {line_number} lacks a nonempty record_id")
                if record_id in record_ids:
                    raise ValueError(f"Duplicate pair record_id: {record_id}")
                record_ids.add(record_id)
                if pair.get("consistency_eligible") is not True:
                    continue

                dog_id, car_id = pair.get("dog_sample_id"), pair.get("car_sample_id")
                if (dog_id not in SUPPORT_HORIZONS or dog_id not in sample_ids
                        or car_id not in sample_ids or not car_id.startswith("car_")):
                    raise ValueError(f"Reviewed pair {record_id} must reference a fixed support dog and cached car")
                if pair.get("group") != "train":
                    raise ValueError(f"Reviewed pair {record_id} is not in the train group")
                if (pair.get("factor_mask") != [True, True, False]
                        or any(type(flag) is not bool for flag in pair["factor_mask"])):
                    raise ValueError(f"Reviewed pair {record_id} must use factor_mask [true,true,false]")
                horizons = pair.get("comparison_horizons")
                if (not isinstance(horizons, list) or len(horizons) != 2
                        or any(type(h) is not int or not 1 <= h <= 80 for h in horizons)):
                    raise ValueError(f"Reviewed pair {record_id} has invalid comparison_horizons")
                dog_horizon, car_horizon = horizons
                if dog_horizon != SUPPORT_HORIZONS[dog_id]:
                    raise ValueError(f"Reviewed pair {record_id} dog horizon differs from fixed support horizon")
                if int(self.cache["valid_mask"][self._index[dog_id]].sum()) != dog_horizon:
                    raise ValueError(f"Reviewed pair {record_id} dog cache mask does not match its horizon")
                if int(self.cache["valid_mask"][self._index[car_id]].sum()) < car_horizon:
                    raise ValueError(f"Reviewed pair {record_id} car cache mask does not cover its horizon")

                endpoint = (dog_id, car_id)
                if endpoint in endpoints:
                    raise ValueError(f"Duplicate reviewed pair endpoints: {endpoint}")
                endpoints.add(endpoint)
                counts[dog_id] += 1
                rows.append(pair)

        if len(rows) != 86 or counts != Counter({
                "dog_000431": 45, "dog_000433": 20, "dog_000446": 10,
                "dog_000466": 9, "dog_000467": 2}):
            raise ValueError(f"Expected the fixed 86 reviewed pairs by support, got {dict(counts)}")
        return rows

    def get_sample(self, sample_id):
        index = self._index[sample_id]
        inputs = {key: value[index] for key, value in self.cache["inputs"].items()}
        return inputs, self.cache["trajectory"][index], self.cache["valid_mask"][index]

    def frame_yaw(self, sample_id):
        return self.cache["task_frame_yaw"][self._index[sample_id]]

    def sample_epoch(self, rng: random.Random):
        sample_ids = list(self.support_ids)
        rng.shuffle(sample_ids)
        return [rng.choice(self.pairs_by_target[sample_id]) for sample_id in sample_ids]
