"""Native 0.1 m map navigation, ported from head-tartan commit 1d1fb4e01a8e737abd93483dc3ac02142c32e744."""

import heapq
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label


class RouteUnavailable(ValueError):
    """A map or goal cannot support a route under the frozen navigation rules."""


def local_xy(points, origin, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return (np.asarray(points) - origin) @ np.array([[c, -s], [s, c]])


class NavigationMap:
    def __init__(self, path):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        self.grid = np.load(self.path / "traversability.npy", mmap_mode="r")
        self._clearance = None
        self.origin = np.asarray(self.metadata["origin_xy_m"], dtype=float)
        self.resolution = float(self.metadata["resolution_m"])
        if (self.grid.ndim != 2 or not np.issubdtype(self.grid.dtype, np.integer)
                or list(self.grid.shape) != self.metadata["shape_hw"]):
            raise ValueError("map grid must be a 2-D integer array matching metadata shape_hw")
        if self.origin.shape != (2,) or not np.isfinite(self.origin).all():
            raise ValueError("map origin_xy_m must contain two finite coordinates")
        if not np.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("map resolution_m must be finite and positive")
        if not {str(i) for i in range(5)}.issubset(self.metadata.get("state_encoding", {})):
            raise ValueError("map state_encoding must define labels 0 through 4")
        robot_radius = self.metadata.get("robot_radius_m")
        if robot_radius is not None and not np.isclose(float(robot_radius), 0.35, rtol=0, atol=1e-9):
            raise ValueError("native map is not inflated for the required 0.35 m robot radius")

    def cells(self, xy_nwu):
        xy_nwu = np.asarray(xy_nwu, dtype=float)
        if xy_nwu.shape[-1:] != (2,) or not np.isfinite(xy_nwu).all():
            raise ValueError("coordinates must end in two finite NWU values")
        xy_ned = xy_nwu * [1., -1.]
        cr = np.floor((xy_ned - self.origin) / self.resolution).astype(int)
        return cr[..., ::-1]

    def xy(self, rc):
        rc = np.asarray(rc, dtype=float)
        if rc.shape[-1:] != (2,) or not np.isfinite(rc).all():
            raise ValueError("grid coordinates must end in two finite row/column values")
        ned = self.origin + (rc[..., ::-1] + .5) * self.resolution
        return ned * [1., -1.]

    def _local_patch(self, start_xy, goal_xy, radius):
        start_xy, goal_xy = np.asarray(start_xy, dtype=float), np.asarray(goal_xy, dtype=float)
        if (start_xy.shape != (2,) or goal_xy.shape != (2,)
                or not np.isfinite(start_xy).all() or not np.isfinite(goal_xy).all()):
            raise RouteUnavailable("start_and_goal_must_be_finite_xy")
        if not np.isfinite(radius) or radius <= 2:
            raise RouteUnavailable("invalid_planning_radius")
        if np.linalg.norm(goal_xy - start_xy) > radius - 2:
            raise RouteUnavailable("goal_outside_local_planning_radius")
        endpoints = self.cells(np.stack([start_xy, goal_xy]))
        shape = np.asarray(self.grid.shape)
        if (endpoints < 0).any() or (endpoints >= shape).any():
            raise RouteUnavailable("endpoint_outside_map")
        extent = int(np.ceil(radius / self.resolution))
        lo = np.maximum(endpoints[0] - extent, 0)
        hi = np.minimum(endpoints[0] + extent + 1, shape)
        patch = np.asarray(self.grid[lo[0]:hi[0], lo[1]:hi[1]])
        if not np.isin(patch, [0, 1, 2, 3, 4]).all():
            raise ValueError("map patch contains an undefined traversability label")
        free = np.isin(patch, [1, 2, 4])
        start, goal = [tuple(x - lo) for x in endpoints]
        if not free[start]:
            raise RouteUnavailable("start_not_traversable")
        if not free[goal]:
            raise RouteUnavailable("goal_not_traversable")
        components, _ = label(free)
        if components[start] != components[goal]:
            raise RouteUnavailable("astar_disconnected")
        return patch, free, start, goal, lo

    def route(self, start_xy, goal_xy, radius=60.):
        patch, free, start, goal, lo = self._local_patch(start_xy, goal_xy, radius)
        cost = np.choose(patch, [np.inf, 1., 1.4, np.inf, 1.5])
        path = astar(cost, start, goal)
        if path is None:
            raise RouteUnavailable("astar_disconnected")
        points = self.xy(path + lo)
        if np.linalg.norm(path[-1] - path[0]) < .2 / self.resolution:
            raise RouteUnavailable("task_displacement_below_0.2m")
        if self._clearance is None:
            self._clearance = distance_transform_edt(
                np.pad(np.isin(self.grid, [1, 2, 4]), 1))[1:-1, 1:-1]
        global_rc = path + lo
        clearance = self._clearance[global_rc[:, 0], global_rc[:, 1]]
        edge = np.minimum.reduce([path[:, 0] + 1, path[:, 1] + 1,
                                  free.shape[0] - path[:, 0], free.shape[1] - path[:, 1]])
        clearance = np.minimum(clearance, edge) * self.resolution
        half_width = np.minimum(clearance * .8, 3.)
        half_width = np.maximum(half_width - self.resolution, .01)
        return points, half_width, {"route_cells": len(path),
            "route_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "start_cell_class": int(patch[start]), "goal_cell_class": int(patch[goal]),
            "start_grid_offset_m": float(np.linalg.norm(self.xy(np.asarray(start) + lo) - start_xy)),
            "goal_grid_offset_m": float(np.linalg.norm(self.xy(np.asarray(goal) + lo) - goal_xy)),
            "min_corridor_half_width_m": float(half_width.min())}

    def reference_length(self, start_xy, goal_xy, radius=60.):
        """Return unit-cost grid distance within the configured local planning region."""
        _, free, start, goal, _ = self._local_patch(start_xy, goal_xy, radius)
        cost = np.where(free, 1., np.inf)
        path = astar(cost, start, goal)
        if path is None:
            raise RouteUnavailable("astar_disconnected")
        steps = np.diff(path, axis=0)
        return float(np.hypot(steps[:, 0], steps[:, 1]).sum() * self.resolution)

    def collides(self, points_nwu):
        """Check all linearly interpolated path segments at at most half-cell spacing."""
        points = np.asarray(points_nwu, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("path must be finite [N,2] NWU coordinates")
        if not len(points):
            return False
        samples = [points[0]]
        for start, end in zip(points[:-1], points[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(end - start) / (self.resolution / 2))))
            samples.extend(start + (end - start) * (i / count) for i in range(1, count + 1))
        cells = self.cells(np.asarray(samples))
        outside = ((cells < 0) | (cells >= np.asarray(self.grid.shape))).any(axis=1)
        if outside.any():
            return True
        return bool((~np.isin(self.grid[cells[:, 0], cells[:, 1]], [1, 2, 4])).any())


def astar(cost, start, goal):
    moves = [(dr, dc, np.hypot(dr, dc)) for dr in [-1, 0, 1]
             for dc in [-1, 0, 1] if dr or dc]
    queue, distance, parent, visited = [(0., start)], {start: 0.}, {}, set()
    while queue:
        _, point = heapq.heappop(queue)
        if point in visited:
            continue
        visited.add(point)
        if point == goal:
            result = [point]
            while point in parent:
                point = parent[point]
                result.append(point)
            return np.array(result[::-1])
        for dr, dc, length in moves:
            nxt = point[0] + dr, point[1] + dc
            if not (0 <= nxt[0] < cost.shape[0] and 0 <= nxt[1] < cost.shape[1]):
                continue
            if not np.isfinite(cost[nxt]):
                continue
            if dr and dc and (not np.isfinite(cost[point[0] + dr, point[1]])
                              or not np.isfinite(cost[point[0], point[1] + dc])):
                continue
            candidate = distance[point] + length * float(cost[nxt])
            if candidate < distance.get(nxt, np.inf):
                distance[nxt], parent[nxt] = candidate, point
                heuristic = np.hypot(nxt[0] - goal[0], nxt[1] - goal[1])
                heapq.heappush(queue, (candidate + heuristic, nxt))
    return None


def sample_path(points, widths, query):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    xy = np.column_stack([np.interp(query, arc, points[:, d]) for d in range(2)])
    width = np.interp(query, arc, widths)
    return xy, width, arc[-1]


def corridor_features(points, widths, origin, yaw):
    points = local_xy(points, origin, yaw)
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    edges = np.linspace(0, length, max(1, int(np.ceil(length / 10.))) + 1)
    center, left, right = [], [], []
    for start, end in zip(edges[:-1], edges[1:]):
        xy, width, _ = sample_path(points, widths, np.linspace(start, end, 21))
        tangent = np.gradient(xy, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        center.append(xy)
        left.append(xy + normal * width[:, None])
        right.append(xy - normal * width[:, None])
    all_points = np.stack([center, left, right], axis=1)
    vector = np.diff(all_points, axis=2)
    position = all_points[:, :, :-1]
    orientation = np.arctan2(vector[..., 1], vector[..., 0])
    count = len(center)
    anchor = position[:, 0, 10]
    heading = orientation[:, 0, 10]
    maps = {"point_position": position, "point_vector": vector,
        "point_orientation": orientation, "point_side": np.tile(np.arange(3), (count, 1)),
        "polygon_center": np.column_stack([anchor, heading]),
        "polygon_position": anchor, "polygon_orientation": heading,
        "polygon_type": np.zeros(count, dtype=np.int64),
        "polygon_on_route": np.ones(count, dtype=bool),
        "polygon_tl_status": np.full(count, 3, dtype=np.int64),
        "polygon_has_speed_limit": np.zeros(count, dtype=bool),
        "polygon_speed_limit": np.zeros(count),
        "valid_mask": np.ones((count, 20), dtype=bool)}
    query = np.arange(121, dtype=float)
    reference, _, _ = sample_path(points, widths, query)
    ref_vector = np.diff(reference, axis=0)
    ref_orientation = np.arctan2(ref_vector[:, 1], ref_vector[:, 0])
    valid = query[:-1] < length
    ref_orientation[~valid] = ref_orientation[np.flatnonzero(valid)[-1]]
    ref = {"position": reference[None, :-1], "vector": ref_vector[None],
           "orientation": ref_orientation[None], "valid_mask": valid[None]}
    return maps, ref
