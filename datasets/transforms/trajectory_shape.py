"""Canonical arc-length representations for local XY trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from datasets.transforms.nuplan_future import prefix_arc_lengths


SHAPE_FORMAT = "nuplan_arc_length_shapes_v2"
P8_FORMAT = "nuplan_arc_length_shapes_p8"


def canonicalize_trajectory(xy, mask, num_points, *, shape_format=SHAPE_FORMAT):
    """Resample through the first frame reaching 8 m, up to 80 valid frames."""
    if shape_format not in (SHAPE_FORMAT, P8_FORMAT):
        raise ValueError(f"Unknown shape format: {shape_format}")
    points = np.asarray(xy)
    valid = np.asarray(mask)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"xy must have shape [T, 2], got {points.shape}")
    if valid.shape != (len(points),) or valid.dtype != np.bool_:
        raise ValueError(f"mask must be bool with shape ({len(points)},)")
    if type(num_points) is not int or num_points < 1:
        raise ValueError("num_points must be a positive integer")
    if not valid.any() or (valid[1:] & ~valid[:-1]).any():
        raise ValueError("mask must be a nonempty contiguous true prefix")

    future = np.asarray(points[valid], dtype=np.float64)
    if not np.isfinite(future).all():
        raise ValueError("valid trajectory values must be finite")
    arc = prefix_arc_lengths(future)
    total_length = arc[-1]
    if total_length <= 0.1:
        return np.zeros((num_points, 2), dtype=np.float32)

    # Repeated distances only arise from zero-length segments; keep one
    # coordinate per distance while retaining every nonzero segment endpoint.
    path = np.concatenate((np.zeros((1, 2), dtype=np.float64), future[:len(arc)]), axis=0)
    unique_distances, unique_indices = np.unique(np.concatenate(([0.0], arc)), return_index=True)
    unique_path = path[unique_indices]
    sample_distances = total_length * (np.arange(1, num_points + 1, dtype=np.float64) / num_points)
    sampled = np.column_stack((
        np.interp(sample_distances, unique_distances, unique_path[:, 0]),
        np.interp(sample_distances, unique_distances, unique_path[:, 1]),
    ))
    scale = 8.0 if shape_format == P8_FORMAT else total_length
    return (sampled / scale).astype(np.float32)


def trajectory_time_views(xy, mask, num_points, views):
    """Auxiliary raw-XY views; keep reconstruction GT and observations unchanged."""
    import torch

    if (xy.ndim != 3 or xy.shape[-1] != 2 or mask.shape != xy.shape[:2]
            or mask.dtype != torch.bool or type(num_points) is not int or num_points < 1):
        raise ValueError("Trajectory views require [B,T,2] XY, bool [B,T] mask and positive point count")
    if not mask.any(-1).all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("Trajectory views require nonempty valid prefixes")
    if not torch.isfinite(xy[mask]).all():
        raise ValueError("Valid trajectory coordinates must be finite")
    settings = torch.as_tensor(views, device=xy.device, dtype=xy.dtype)
    if (settings.ndim != 2 or settings.shape[1] != 2 or len(settings) < 2
            or not torch.isfinite(settings).all() or not (settings > 0).all()):
        raise ValueError("Views must contain positive finite [scale,time_power] pairs")
    phase = torch.arange(1, num_points + 1, device=xy.device, dtype=xy.dtype) / num_points
    rows = []
    for points, valid in zip(xy, mask):
        future = points[valid]
        path = torch.cat((points.new_zeros(1, 2), future), dim=0)
        positions = phase[None].pow(settings[:, 1:]) * len(future)
        lower = positions.floor().long().clamp(max=len(future) - 1)
        fraction = (positions - lower).unsqueeze(-1)
        sampled = path[lower] + fraction * (path[lower + 1] - path[lower])
        rows.append(sampled * settings[:, 0, None, None])
    return torch.stack(rows)


def load_shape_prototypes(path):
    """Load and validate a saved nuPlan arc-length prototype dictionary."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("format") not in (SHAPE_FORMAT, P8_FORMAT):
        raise ValueError(f"prototype format must be {SHAPE_FORMAT!r} or {P8_FORMAT!r}")
    centers = np.asarray(value.get("centers"), dtype=np.float64)
    count = value.get("count")
    num_points = value.get("num_points")
    if (type(count) is not int or count < 2 or type(num_points) is not int or num_points < 1
            or centers.shape != (count, num_points, 2)):
        raise ValueError("centers shape must match count and num_points")
    if not np.isfinite(centers).all():
        raise ValueError("centers must be finite")
    if len(np.unique(centers.reshape(count, -1), axis=0)) != count:
        raise ValueError("prototype centers must not be exactly identical")
    return value
