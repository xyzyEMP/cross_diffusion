import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from evaluation.native_navigation import NavigationMap, RouteUnavailable
from scripts.evaluate import controller_segment, rollout as legacy_rollout
from scripts.evaluate import MAX_ACTIONS
from scripts.evaluate_transfer import (evaluate_native, load_native_tasks, native_rollout, TASK_COUNTS,
                                       validate_native_map)
from scripts.train_transfer import SPLSelection, strict_navigation_validate


class StraightPlanner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, inputs):
        torch.rand(1)
        prediction = torch.zeros(1, 1, 80, 4)
        prediction[0, 0, :, 0] = torch.arange(1, 81) * .1
        prediction[..., 2] = 1
        return {}, {"prediction": prediction}


class NativePlanner(torch.nn.Module):
    def __init__(self, distance=.25):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))
        self.distance = distance
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        prediction = torch.zeros(1, 1, 80, 4)
        prediction[0, 0, :, 0] = torch.linspace(self.distance / 80, self.distance, 80)
        prediction[..., 2] = 1
        return {}, {"prediction": prediction}


class FakeNavigation:
    def __init__(self, reference_length=None, collision_sequence=(), route_fail_on=None):
        self.fixed_reference_length = reference_length
        self.collision_sequence = list(collision_sequence)
        self.route_fail_on = route_fail_on
        self.route_calls = 0
        self.collision_calls = 0

    def reference_length(self, start, goal):
        if self.fixed_reference_length is not None:
            return self.fixed_reference_length
        return float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))

    def route(self, start, goal):
        self.route_calls += 1
        if self.route_calls == self.route_fail_on:
            raise RouteUnavailable("test_route_unavailable")
        return np.array([[*start], [*goal]]), np.ones(2), {}

    def collides(self, points):
        call = self.collision_calls
        self.collision_calls += 1
        return self.collision_sequence[call] if call < len(self.collision_sequence) else False


def fake_corridor_features(_route, _widths, _current, _yaw):
    position = np.zeros((1, 3, 20, 2), dtype=float)
    vector = np.zeros_like(position)
    return {"point_position": position, "point_vector": vector}, {}


def feature_config():
    return SimpleNamespace(future_len=80, lane_len=20, route_len=20, lane_state_dim=12, route_state_dim=12,
                           lane_num=4, route_num=4, agent_num=1, time_len=21, agent_state_dim=11,
                           static_objects_num=1, static_objects_state_dim=10,
                           observation_normalizer=lambda x: x)


class NativeEvaluationTests(unittest.TestCase):
    def write_map(self, root, blocked=False):
        grid = np.ones((100, 100), dtype=np.uint8)
        if blocked:
            grid[5:15, 20] = 3
        np.save(root / "traversability.npy", grid)
        (root / "metadata.json").write_text(json.dumps({
            "origin_xy_m": [0., 0.], "resolution_m": .1,
            "shape_hw": [100, 100], "robot_radius_m": .35,
            "state_encoding": {str(i): name for i, name in enumerate(
                ("unknown", "free_ground_or_driveway", "low_plant", "inflated_obstacle", "natural_landscape"))},
        }))
        return NavigationMap(root)

    def record(self, yaw=0.):
        return {"sample_id": "task", "episode_id": "anymal_P2013",
                "start_xy_nwu": np.array([1., -3.]) if yaw else np.array([1., -1.]),
                "start_yaw_nwu": yaw, "goal_xy_nwu": [1., -1.] if yaw else [3., -1.]}

    def test_native_map_protocol_rejects_resolution_or_encoding_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            navigation = self.write_map(Path(folder))
            validate_native_map(navigation)
            navigation.resolution = .5
            with self.assertRaises(ValueError):
                validate_native_map(navigation)
            navigation.resolution = .1
            navigation.metadata["state_encoding"]["1"] = "obstacle"
            with self.assertRaises(ValueError):
                validate_native_map(navigation)

    def test_closed_loop_world_rotation_spl_and_rng_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            navigation = self.write_map(Path(folder))
            model = StraightPlanner().train()
            rng = torch.get_rng_state()
            rows, metrics = evaluate_native(model, feature_config(), [self.record(np.pi / 2)],
                                             navigation, [11, 23, 47])
            self.assertTrue(model.training)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(row["success"] == 1 for row in rows))
            self.assertAlmostEqual(metrics["spl"], 1., places=5)

    def test_collision_stays_in_denominator_and_invalid_input_does_not(self):
        with tempfile.TemporaryDirectory() as folder:
            navigation = self.write_map(Path(folder), blocked=True)
            with mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 5):
                rows, metrics = evaluate_native(StraightPlanner(), feature_config(), [self.record()],
                                                 navigation, [11])
            self.assertTrue(rows[0]["included_in_denominator"])
            self.assertEqual(rows[0]["termination_reason"], "timeout")
            self.assertEqual(rows[0]["collision"], 1)
            self.assertEqual(rows[0]["actions"], 5)
            self.assertEqual(metrics["spl"], 0.)
            record = self.record()
            record["start_xy_nwu"] = np.array([-1., -1.])
            with self.assertRaisesRegex(ValueError, "Incomplete native validation"):
                evaluate_native(StraightPlanner(), feature_config(), [record], navigation, [11])
            rows, metrics = evaluate_native(StraightPlanner(), feature_config(), [record], navigation,
                                            [11], require_complete=False)
            self.assertFalse(rows[0]["included_in_denominator"])
            self.assertIsNone(rows[0]["shortest_path_m"])
            self.assertIsNone(metrics)

    def test_native_goal_already_close_stops_without_route_or_inference(self):
        navigation = FakeNavigation(reference_length=.1)
        model = NativePlanner()
        with mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features):
            row = native_rollout(self.record(), feature_config(), model, navigation, 0)
        self.assertEqual((row["termination_reason"], row["success"], row["actions"], row["replans"]),
                         ("success", 1, 1, 0))
        self.assertTrue(row["stop_called"])
        self.assertEqual((navigation.route_calls, model.calls), (0, 0))

    def test_native_stop_requires_budget_after_last_move(self):
        self.assertEqual(MAX_ACTIONS, 500)
        navigation = FakeNavigation()
        model = NativePlanner()
        record = self.record()
        record["goal_xy_nwu"] = [1.25, -1.]
        with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
              mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 1)):
            row = native_rollout(record, feature_config(), model, navigation, 0)
        self.assertEqual((row["termination_reason"], row["success"], row["actions"]), ("timeout", 0, 1))
        self.assertFalse(row["stop_called"])

        navigation = FakeNavigation()
        model = NativePlanner()
        record = self.record()
        record["goal_xy_nwu"] = [1.25, -1.]
        with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
              mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 2)):
            row = native_rollout(record, feature_config(), model, navigation, 0)
        self.assertEqual((row["termination_reason"], row["success"], row["actions"], row["replans"]),
                         ("success", 1, 2, 1))
        self.assertTrue(row["stop_called"])

    def test_native_stop_distance_uses_strict_point_two_meter_boundary(self):
        for distance, expected in ((.199, "success"), (.2, "timeout"), (.201, "timeout")):
            navigation = FakeNavigation(reference_length=distance)
            model = NativePlanner()
            with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
                  mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 1)):
                row = native_rollout(self.record(), feature_config(), model, navigation, 0)
            self.assertEqual(row["termination_reason"], expected, msg=f"distance={distance}")
            if distance < .2:
                self.assertEqual((row["actions"], row["replans"], navigation.route_calls, model.calls),
                                 (1, 0, 0, 0))
            else:
                self.assertEqual((row["actions"], row["replans"], navigation.route_calls, model.calls),
                                 (1, 1, 1, 1))

    def test_native_budget_is_consumed_without_three_round_stuck_failure(self):
        navigation = FakeNavigation()
        model = NativePlanner(distance=0.)
        with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
              mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 3)):
            row = native_rollout(self.record(), feature_config(), model, navigation, 0)
        self.assertEqual(row["termination_reason"], "timeout")
        self.assertEqual((row["stuck"], row["actions"], row["replans"]), (0, 3, 3))
        self.assertFalse(row["stop_called"])

    def test_native_route_failure_after_move_does_not_consume_action(self):
        navigation = FakeNavigation(route_fail_on=2)
        model = NativePlanner()
        record = self.record()
        record["goal_xy_nwu"] = [1.8, -1.]
        with mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features):
            row = native_rollout(record, feature_config(), model, navigation, 0)
        self.assertEqual(row["termination_reason"], "route_failure")
        self.assertTrue(row["included_in_denominator"])
        self.assertEqual((row["actions"], row["replans"], navigation.route_calls, model.calls), (1, 1, 2, 1))

        navigation = FakeNavigation(route_fail_on=1)
        with mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features):
            row = native_rollout(record, feature_config(), model, navigation, 0)
        self.assertEqual(row["termination_reason"], "input_failure")
        self.assertFalse(row["included_in_denominator"])
        self.assertEqual((row["actions"], row["replans"]), (0, 0))

    def test_native_collision_consumes_action_without_motion_then_can_recover(self):
        navigation = FakeNavigation(collision_sequence=(True, False, False, False))
        model = NativePlanner()
        record = self.record()
        record["goal_xy_nwu"] = [1.8, -1.]
        with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
              mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 5)):
            row = native_rollout(record, feature_config(), model, navigation, 0)
        self.assertEqual((row["termination_reason"], row["success"], row["collision"]), ("success", 1, 1))
        self.assertEqual(row["actions"], 5)
        self.assertEqual(row["replans"], 4)
        self.assertTrue(row["stop_called"])
        self.assertAlmostEqual(row["path_length_m"], .75, places=5)

    def test_controller_segment_keeps_tail_short_segments_and_bends(self):
        tail = controller_segment(np.array([[.1, 0.], [.2, 0.], [.3, 0.]]))
        np.testing.assert_allclose(tail[-1], [.25, 0.], atol=1e-7)

        short = controller_segment(np.array([[.08, 0.]]))
        np.testing.assert_allclose(short[-1], [.08, 0.], atol=1e-7)

        bend = controller_segment(np.array([[.1, 0.], [.1, .1]]))
        self.assertTrue(np.any(np.all(np.isclose(bend, [.1, 0.]), axis=1)))

    def test_controller_segment_rejects_non_finite_trajectory(self):
        with self.assertRaises(ValueError):
            controller_segment(np.array([[np.nan, 0.]]))

    def test_legacy_rollout_stop_budget_and_collision_accounting(self):
        record = {"sample_id": "legacy", "episode_id": "legacy_episode", "segment_index": 0,
                  "anchor_index": 0, "segment_end_index": 1, "map_id": "map", "branch": "main",
                  "fixed_goal": {"xy_local": [1., 0.]}, "route_set": {"map_reference": "unused"}}
        prepared = (None, np.zeros((8, 8), dtype=bool), np.array([2, 2]), None,
                    np.array([[3, 3]]), 1., None, False)
        route_result = (np.ones(1, dtype=bool),)

        def run(distances, collision, max_replans):
            with (mock.patch("scripts.evaluate.np.load", return_value=np.zeros((1, 3))),
                  mock.patch("scripts.evaluate.prepare_episode", return_value=prepared),
                  mock.patch("scripts.evaluate.astar", side_effect=[(None, d) for d in distances]),
                  mock.patch("scripts.evaluate.route_inputs", return_value=({}, {"route_candidate_mask": route_result[0]})),
                  mock.patch("scripts.evaluate.path_collision", return_value=(collision, None)),
                  mock.patch("torch.cuda.manual_seed"), mock.patch("torch.cuda.synchronize")):
                return legacy_rollout(record, feature_config(), StraightPlanner(), 0,
                                      max_replans=max_replans)

        exhausted = run([.5], False, 1)
        self.assertEqual((exhausted["termination_reason"], exhausted["actions"], exhausted["replans"]),
                         ("timeout", 1, 1))
        stopped = run([.5, .1], False, 2)
        self.assertEqual((stopped["termination_reason"], stopped["success"], stopped["actions"],
                          stopped["replans"]), ("success", 1, 2, 1))
        self.assertTrue(stopped["stop_called"])
        blocked = run([.5, .5], True, 2)
        self.assertEqual((blocked["termination_reason"], blocked["collision"], blocked["actions"],
                          blocked["replans"], blocked["path_length_m"]), ("timeout", 1, 2, 2, 0.))

    def test_task_mean_drives_selection_when_source_group_sizes_differ(self):
        records = [
            {"sample_id": "group_a_1", "scenario_id": "group_a", "spl_by_round": (1., .6)},
            {"sample_id": "group_a_2", "scenario_id": "group_a", "spl_by_round": (1., .6)},
            {"sample_id": "group_a_3", "scenario_id": "group_a", "spl_by_round": (1., .6)},
            {"sample_id": "group_b_1", "scenario_id": "group_b", "spl_by_round": (0., .7)},
        ]
        model = torch.nn.Linear(1, 1)
        round_index = 0

        def fake_rollout(record, _config, _model, _navigation, _task_index, _seed):
            spl = record["spl_by_round"][round_index]
            return {"sample_id": record["sample_id"], "episode_id": record["scenario_id"],
                    "included_in_denominator": True,
                    "spl": spl, "success": int(spl > 0),
                    "collision": 0, "stuck": 0, "route_failure": 0, "goal_progress": spl}

        selector = SPLSelection(min_epochs=1, patience=8)
        with mock.patch("scripts.evaluate_transfer.native_rollout", side_effect=fake_rollout):
            first_rows, first_metrics = strict_navigation_validate(
                model, None, records, [11, 23, 47], object())
            round_index = 1
            second_rows, second_metrics = strict_navigation_validate(
                model, None, records, [11, 23, 47], object())

        self.assertEqual(len(first_rows), 12)
        self.assertEqual(len(second_rows), 12)
        self.assertAlmostEqual(first_metrics["spl"], .75)
        self.assertAlmostEqual(second_metrics["spl"], .625)
        selector.update(1, first_metrics["spl"])
        selector.update(2, second_metrics["spl"])
        self.assertEqual(selector.best, {"epoch": 1, "spl": .75})

    def test_frozen_task_ids_and_observed_start_from_mapped_scenarios(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mapping, rows = {}, []
            for scenario_id, count in TASK_COUNTS["val"].items():
                name = "sd_" + scenario_id + ".pkl"
                mapping[name] = "."
                state = {"position": np.tile([1., -1., 0.], (300, 1)),
                         "heading": np.zeros(300), "valid": np.ones(300, dtype=bool)}
                with (root / name).open("wb") as stream:
                    pickle.dump({"metadata": {"sdc_id": "ego"},
                                 "tracks": {"ego": {"state": state}}}, stream)
                for step in range(20, 20 + count):
                    rows.append({"sample_id": f"{scenario_id}_{step:06d}", "scenario_id": scenario_id,
                                 "current_step": step, "goal_xy_nwu": [3., -1.]})
            with (root / "dataset_mapping.pkl").open("wb") as stream:
                pickle.dump(mapping, stream)
            manifest = root / "val.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in rows))
            tasks = load_native_tasks(manifest, root, "val")
            self.assertEqual([r["sample_id"] for r in tasks], [r["sample_id"] for r in rows])
            np.testing.assert_array_equal(tasks[0]["start_xy_nwu"], [1., -1.])
            manifest.write_text("\n".join(json.dumps(row) for row in rows[:-1]))
            with self.assertRaises(ValueError):
                load_native_tasks(manifest, root, "val")


if __name__ == "__main__":
    unittest.main()
