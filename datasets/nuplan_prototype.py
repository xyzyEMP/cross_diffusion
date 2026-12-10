from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.paired_transfer_dataset import INPUT_KEYS
from datasets.nuplan_packed_source import PackedNuPlanSource


class NuPlanPrototypeDataset(Dataset):
    """Lazy adapter for official Diffusion Planner nuPlan feature windows."""

    def __init__(self, root, manifest, config, pack_manifest=None):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"Source data root is not a directory: {self.root}")
        entries = json.loads(Path(manifest).read_text())
        if not isinstance(entries, list) or not entries:
            raise ValueError("Source manifest must be a nonempty JSON list of relative NPZ paths")

        # Forked loader workers share one byte array instead of copying millions of Python strings.
        if not all(isinstance(entry, str) and entry for entry in entries):
            raise ValueError("Source manifest paths must be nonempty strings")
        width = max(len(entry.encode()) for entry in entries)
        self.files = np.empty(len(entries), dtype=f"S{width}")
        basenames = set()
        for index, entry in enumerate(entries):
            if not isinstance(entry, str) or not entry or "\\" in entry:
                raise ValueError("Source manifest paths must be nonempty relative POSIX paths")
            relative = Path(entry)
            if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                    or (len(entry) > 1 and entry[1] == ":") or relative.suffix != ".npz"):
                raise ValueError(f"Unsafe source manifest path: {entry!r}")
            if relative.name in basenames:
                raise ValueError(f"Duplicate source window in manifest: {entry}")
            basenames.add(relative.name)
            self.files[index] = entry.encode()
            entries[index] = None

        self.config = config
        self.packed_source = (PackedNuPlanSource(self.root, pack_manifest, self.files)
                              if pack_manifest is not None else None)

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _float_tensor(value, key, shape, sample_id):
        value = np.asarray(value)
        if value.shape != shape or not np.issubdtype(value.dtype, np.number):
            raise ValueError(f"{sample_id}: {key} must be numeric with shape {shape}, got {value.shape}")
        tensor = torch.as_tensor(value, dtype=torch.float32).clone()
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{sample_id}: {key} contains non-finite values")
        return tensor

    @staticmethod
    def _bool_tensor(value, key, shape, sample_id):
        value = np.asarray(value)
        if value.shape != shape or value.dtype != np.bool_:
            raise ValueError(f"{sample_id}: {key} must be bool with shape {shape}, got {value.shape}")
        return torch.from_numpy(value.copy())

    def __getitem__(self, index):
        sample_id = self.files[index].decode()
        path = self.root / sample_id
        if self.packed_source is None and not path.resolve(strict=True).is_relative_to(self.root):
            raise ValueError(f"Source path escapes data root: {sample_id}")
        c = self.config
        source = BytesIO(self.packed_source.read(index)) if self.packed_source is not None else path
        with np.load(source, allow_pickle=False) as data:
            for key in ("map_name", "token"):
                if key not in data or data[key].shape != ():
                    raise ValueError(f"{sample_id}: {key} must be a scalar")
            map_name, token = data["map_name"].item(), data["token"].item()
            if isinstance(map_name, bytes):
                map_name = map_name.decode()
            if isinstance(token, bytes):
                token = token.decode()
            if not isinstance(map_name, str) or not isinstance(token, str):
                raise ValueError(f"{sample_id}: map_name and token must be strings")
            if Path(sample_id).name != f"{map_name}_{token}.npz":
                raise ValueError(f"{sample_id}: NPZ identity differs from filename")

            neighbors = np.asarray(data["neighbor_agents_past"])
            if (neighbors.ndim != 3 or neighbors.shape[0] < c.agent_num
                    or neighbors.shape[1:] != (c.time_len, c.agent_state_dim)):
                raise ValueError(f"{sample_id}: incompatible neighbor_agents_past shape {neighbors.shape}")
            inputs = {
                "ego_current_state": self._float_tensor(
                    data["ego_current_state"], "ego_current_state", (10,), sample_id),
                "neighbor_agents_past": self._float_tensor(
                    neighbors[:c.agent_num], "neighbor_agents_past",
                    (c.agent_num, c.time_len, c.agent_state_dim), sample_id),
                "static_objects": self._float_tensor(
                    data["static_objects"], "static_objects",
                    (c.static_objects_num, c.static_objects_state_dim), sample_id),
                "lanes": self._float_tensor(
                    data["lanes"], "lanes", (c.lane_num, c.lane_len, c.lane_state_dim), sample_id),
                "lanes_speed_limit": self._float_tensor(
                    data["lanes_speed_limit"], "lanes_speed_limit", (c.lane_num, 1), sample_id),
                "lanes_has_speed_limit": self._bool_tensor(
                    data["lanes_has_speed_limit"], "lanes_has_speed_limit", (c.lane_num, 1), sample_id),
                "route_lanes": self._float_tensor(
                    data["route_lanes"], "route_lanes", (c.route_num, c.route_len, c.route_state_dim), sample_id),
                "route_lanes_speed_limit": self._float_tensor(
                    data["route_lanes_speed_limit"], "route_lanes_speed_limit", (c.route_num, 1), sample_id),
                "route_lanes_has_speed_limit": self._bool_tensor(
                    data["route_lanes_has_speed_limit"], "route_lanes_has_speed_limit",
                    (c.route_num, 1), sample_id),
            }
            if set(inputs) != INPUT_KEYS:
                raise AssertionError("NuPlan observation fields differ from INPUT_KEYS")

            future = np.asarray(data["ego_agent_future"])
            if (future.ndim != 2 or future.shape[1] != 3
                    or not 1 <= len(future) <= c.future_len
                    or not np.issubdtype(future.dtype, np.number)):
                raise ValueError(
                    f"{sample_id}: ego_agent_future must be numeric [1..{c.future_len},3], got {future.shape}")
            valid_count = len(future)
            if "ego_future_valid_mask" in data:
                future_mask = np.asarray(data["ego_future_valid_mask"])
                if future_mask.shape != (c.future_len,) or future_mask.dtype != np.bool_:
                    raise ValueError(
                        f"{sample_id}: ego_future_valid_mask must be bool with shape ({c.future_len},), "
                        f"got {future_mask.shape}")
                if len(future) != len(future_mask):
                    raise ValueError(
                        f"{sample_id}: ego_future_valid_mask length must match ego_agent_future rows")
                if not future_mask.any() or (future_mask[1:] & ~future_mask[:-1]).any():
                    raise ValueError(
                        f"{sample_id}: ego_future_valid_mask must be a nonempty contiguous true prefix")
                valid_count = int(future_mask.sum())
                if np.any(future[valid_count:] != 0):
                    raise ValueError(
                        f"{sample_id}: invalid ego_agent_future rows must be zero padded")
            future = torch.as_tensor(future[:valid_count], dtype=torch.float32)
            if not torch.isfinite(future).all():
                raise ValueError(f"{sample_id}: ego_agent_future contains non-finite values")
            trajectory = torch.zeros((c.future_len, 4), dtype=torch.float32)
            trajectory[:valid_count, :2] = future[:, :2]
            trajectory[:valid_count, 2] = future[:, 2].cos()
            trajectory[:valid_count, 3] = future[:, 2].sin()
            valid_mask = torch.arange(c.future_len) < valid_count

        return inputs, trajectory, valid_mask, sample_id


def full_source_batches(size, support_size, query_size, seed, epoch):
    """Yield seeded episodic batches that cover every source row once."""
    if size <= support_size or support_size < 1 or query_size < 1:
        raise ValueError("size must exceed positive support_size; query_size must be positive")

    capacity = support_size + query_size
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(size, generator=generator)
    if size < capacity:
        yield order.tolist()
        return

    whole_batches, tail = divmod(size, capacity)
    merge_tail = 0 < tail <= support_size
    regular_batches = whole_batches - int(merge_tail)
    for batch_index in range(regular_batches):
        start = batch_index * capacity
        yield order[start:start + capacity].tolist()
    if merge_tail:
        yield order[regular_batches * capacity:].tolist()
    elif tail:
        start = whole_batches * capacity
        yield order[start:].tolist()
