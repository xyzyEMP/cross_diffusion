from __future__ import annotations

import numpy as np

from evaluation.native_navigation import local_xy


def aligned_future(poses_nwu, origin_xy_nwu, heading_nwu) -> tuple[np.ndarray, np.ndarray]:
    """Express future NWU poses in the current lcam_front frame with a valid-prefix mask."""
    try:
        poses = np.asarray(poses_nwu, dtype=np.float64)
        origin = np.asarray(origin_xy_nwu, dtype=np.float64)
        heading = np.asarray(heading_nwu, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("poses, origin, and heading must be numeric") from exc
    if poses.ndim != 2 or poses.shape[1:] != (3,) or not len(poses):
        raise ValueError("poses_nwu must be a nonempty [N,3] array")
    if origin.shape != (2,) or heading.shape != ():
        raise ValueError("origin_xy_nwu must be [2] and heading_nwu must be scalar")
    if not np.isfinite(poses).all() or not np.isfinite(origin).all() or not np.isfinite(heading):
        raise ValueError("poses, origin, and heading must be finite")

    count = min(len(poses), 80)
    future = np.zeros((80, 3), dtype=np.float32)
    valid_mask = np.zeros(80, dtype=np.bool_)
    future[:count, :2] = local_xy(poses[:count, :2], origin, heading)
    delta = poses[:count, 2] - heading
    future[:count, 2] = np.arctan2(np.sin(delta), np.cos(delta))
    valid_mask[:count] = True
    return future, valid_mask
