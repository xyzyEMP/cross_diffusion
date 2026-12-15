"""Shared future-window contract for nuPlan feature generation and NPZ readers."""

import numpy as np


FUTURE_FRAMES = 80


def prefix_arc_lengths(valid_xy):
    """Metres from the local origin through the first frame reaching 8 m, at most 80 frames."""
    future = np.asarray(valid_xy[:FUTURE_FRAMES], dtype=np.float64)
    steps = np.diff(future, axis=0, prepend=np.zeros((1, 2), dtype=np.float64))
    arc = np.cumsum(np.linalg.norm(steps, axis=1))
    return arc[:np.searchsorted(arc, 8.0, side="left") + 1]


def prepare_nuplan_future(data):
    """Apply the ego horizon to all future labels before writing an official DP window."""
    ego = np.asarray(data["ego_agent_future"])
    neighbors = np.asarray(data["neighbor_agents_future"])
    if "ego_future_valid_mask" in data:
        raise ValueError("Expected an unprocessed nuPlan window")
    if (ego.ndim != 2 or ego.shape[1] != 3 or not len(ego) or neighbors.ndim != 3
            or neighbors.shape[1:] != ego.shape):
        raise ValueError("Expected [T,3] ego and [N,T,3] neighbor futures with matching times")
    if not np.isfinite(ego).all() or not np.isfinite(neighbors).all():
        raise ValueError("Non-finite nuPlan future")
    count = len(prefix_arc_lengths(ego[:, :2]))
    target = np.zeros((FUTURE_FRAMES, 3), dtype=ego.dtype)
    target[:count] = ego[:count]
    agents = np.zeros((len(neighbors), FUTURE_FRAMES, 3), dtype=neighbors.dtype)
    agents[:, :count] = neighbors[:, :count]
    return dict(data, ego_agent_future=target, ego_future_valid_mask=np.arange(FUTURE_FRAMES) < count,
                neighbor_agents_future=agents)


def read_future(data, sample_id):
    """Validate the saved horizon instead of inferring one from padded values."""
    for key in ("ego_agent_future", "ego_future_valid_mask"):
        if key not in data:
            raise ValueError(f"{sample_id}: missing {key}")
    future = np.asarray(data["ego_agent_future"])
    mask = np.asarray(data["ego_future_valid_mask"])
    if (future.ndim != 2 or future.shape[1] != 3
            or not np.issubdtype(future.dtype, np.number)):
        raise ValueError(f"{sample_id}: ego_agent_future must be numeric [T,3], got {future.shape}")
    if mask.shape != (FUTURE_FRAMES,) or mask.dtype != np.bool_:
        raise ValueError(f"{sample_id}: ego_future_valid_mask must be bool with shape ({FUTURE_FRAMES},)")
    if len(future) != len(mask):
        raise ValueError(f"{sample_id}: ego_future_valid_mask length must match ego_agent_future rows")
    if not mask.any() or (mask[1:] & ~mask[:-1]).any():
        raise ValueError(f"{sample_id}: ego_future_valid_mask must be a nonempty contiguous true prefix")
    count = int(mask.sum())
    if np.any(future[count:] != 0):
        raise ValueError(f"{sample_id}: invalid ego_agent_future rows must be zero padded")
    if not np.isfinite(future[:count]).all():
        raise ValueError(f"{sample_id}: ego_agent_future contains non-finite values")
    if len(prefix_arc_lengths(future[:count, :2])) != count:
        raise ValueError(f"{sample_id}: mask extends beyond the first 8 m or 80 frames")
    return future, mask
