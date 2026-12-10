import copy

import numpy as np

import evaluation.goal_benchmark as gb
from evaluation.shortest_path import astar, inflate


def test_astar_is_goal_sensitive_and_deterministic():
    blocked = np.zeros((10, 10), dtype=bool)
    blocked[4, 1:9] = True
    blocked[4, 5] = False
    path_a, distance_a = astar(blocked, (1, 1), (8, 1))
    path_b, distance_b = astar(blocked, (1, 1), (8, 8))
    path_b_repeat, distance_b_repeat = astar(blocked, (1, 1), (8, 8))
    assert not np.array_equal(path_a, path_b)
    assert np.array_equal(path_b, path_b_repeat)
    assert distance_b == distance_b_repeat


def test_disconnected_goal_is_explicit():
    blocked = np.zeros((8, 8), dtype=bool)
    blocked[3, :] = True
    path, distance = astar(blocked, (1, 1), (6, 6))
    assert path is None and np.isinf(distance)


def test_footprint_inflation():
    blocked = np.zeros((7, 7), dtype=bool)
    blocked[3, 3] = True
    assert inflate(blocked, .7).sum() == 1
    assert inflate(blocked, 1).sum() == 5
    assert inflate(blocked, 2).sum() == 13


def test_prepare_episode_uses_fixed_goal_and_half_meter_map(tmp_path):
    sparse = np.array([[0, 0, 0, 1]], dtype=np.int64)
    map_path = tmp_path / "occupancy.npy"
    np.save(map_path, sparse)
    record = {"route_set": {"map_reference": str(map_path)},
              "fixed_goal": {"xy_local": [1., 0.]}}

    route, blocked, start, goal, cells, shortest, free_start, invalid = gb.prepare_episode(
        record, "anymal")

    np.testing.assert_array_equal(start, [125, 125])
    np.testing.assert_array_equal(goal, [1., 0.])
    assert cells is not None and shortest == 1.
    assert free_start == tuple(start)
    assert not invalid
    assert route["route_candidate_mask"].any()
    assert blocked.shape == (250, 250)


def test_route_construction_does_not_read_future_trajectory(tmp_path):
    map_path = tmp_path / "occupancy.npy"
    np.save(map_path, np.array([[0, 0, 0, 1]], dtype=np.int64))
    record = {"route_set": {"map_reference": str(map_path)},
              "fixed_goal": {"xy_local": [8., 1.]},
              "trajectory": {"raw_future_xy_yaw": np.zeros((80, 3)).tolist()}}
    original_route = gb.build_from_record(record)[0]
    mutated_future = copy.deepcopy(record)
    future = np.asarray(mutated_future["trajectory"]["raw_future_xy_yaw"], float)
    future[:, :2] = future[::-1, :2] * -9 + 13
    mutated_future["trajectory"]["raw_future_xy_yaw"] = future.tolist()
    mutated_route = gb.build_from_record(mutated_future)[0]

    np.testing.assert_array_equal(original_route["route_candidates_xy"],
                                  mutated_route["route_candidates_xy"])
    np.testing.assert_array_equal(original_route["route_candidate_mask"],
                                  mutated_route["route_candidate_mask"])
    changed_goal = copy.deepcopy(record)
    changed_goal["fixed_goal"]["xy_local"] = [2., 7.]
    changed_route = gb.build_from_record(changed_goal)[0]
    assert not np.array_equal(original_route["route_candidates_xy"],
                              changed_route["route_candidates_xy"])
