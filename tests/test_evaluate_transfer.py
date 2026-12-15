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
                                       validate_native_map, evaluate_native_parallel,
                                       load_navigation_planner, _native_rollout_worker)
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
    def test_loader_applies_domain_only_to_paired_shape_planner(self):
        config = SimpleNamespace(planner="dp_prototype", device="cpu")
        model = torch.nn.Linear(1, 1)
        model.prototype_mode = "paired_shape"
        with (mock.patch("models.diffusion.dp_prototype.DPPrototypePlanner", return_value=model),
              mock.patch("scripts.train_transfer.load_pretrained", return_value={})):
            loaded = load_navigation_planner(config, {}, "checkpoint", "model",
                                             prototype_domain="car")
        self.assertEqual(loaded.prototype_domain, "car")

    def test_loader_rejects_domain_override_for_non_paired_shape_planner(self):
        config = SimpleNamespace(planner="dp_prototype", device="cpu")
        model = torch.nn.Linear(1, 1)
        model.prototype_mode = "deformable"
        with (mock.patch("models.diffusion.dp_prototype.DPPrototypePlanner", return_value=model),
              mock.patch("scripts.train_transfer.load_pretrained", return_value={})):
            with self.assertRaisesRegex(ValueError, "paired_shape"):
                load_navigation_planner(config, {}, "checkpoint", "model",
                                        prototype_domain="dog")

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

    def test_native_action_distance_caps_long_predictions_and_keeps_short_default(self):
        record = self.record()
        record["goal_xy_nwu"] = [20., -1.]
        cases = ((NativePlanner(distance=9.), 8., 8.),
                 (NativePlanner(distance=.1), 8., .1),
                 (NativePlanner(distance=9.), None, .25))
        for model, action_distance_m, expected_distance in cases:
            navigation = FakeNavigation()
            kwargs = {} if action_distance_m is None else {"action_distance_m": action_distance_m}
            with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
                  mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 1)):
                row = native_rollout(record, feature_config(), model, navigation, 0, **kwargs)
            self.assertAlmostEqual(row["path_length_m"], expected_distance, places=5)
        for value in (0., -1., np.nan, np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Action distance"):
                native_rollout(self.record(), feature_config(), NativePlanner(), FakeNavigation(), 0,
                               action_distance_m=value)

    def test_replan_tracks_bend_in_original_frame_and_stops_mid_plan(self):
        record = self.record(yaw=np.pi / 2)
        record["goal_xy_nwu"] = [.5, -2.75]
        navigation = FakeNavigation()
        model = NativePlanner()
        bend = torch.tensor([[[[.25, 0.], [.25, 1.]]]])
        with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
              mock.patch.object(model, "forward", return_value=({}, {"prediction": bend})) as forward,
              mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 4)):
            row = native_rollout(record, feature_config(), model, navigation, 0, replan_steps=4)
        self.assertEqual((row["success"], row["actions"], row["replans"]), (1, 4, 1))
        self.assertEqual((navigation.route_calls, navigation.collision_calls, forward.call_count), (1, 3, 1))
        self.assertAlmostEqual(row["path_length_m"], .75)
        np.testing.assert_allclose(row["final_xy_nwu"], record["goal_xy_nwu"])

    def test_frame_moves_follow_two_timestamps_and_replan_on_collision(self):
        model = NativePlanner()
        prediction = torch.tensor([[[[.1, 0.], [.1, .4], [2., .4]]]])
        for collisions, end in (((), [.5, -2.9]), ((True,), [.6, -2.9])):
            navigation = FakeNavigation(collision_sequence=collisions)
            with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
                  mock.patch.object(model, "forward", return_value=({}, {"prediction": prediction})),
                  mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 3)):
                row = native_rollout(self.record(yaw=np.pi / 2), feature_config(), model, navigation, 0,
                                     action_distance_m=None, replan_steps=2)
            self.assertEqual((row["actions"], row["replans"], navigation.collision_calls), (3, 2, 3))
            np.testing.assert_allclose(row["final_xy_nwu"], end, atol=1e-6)

    def test_replan_interval_exhaustion_and_collision(self):
        cases = ((4, 2., (), 2, 1.25), (8, .375, (), 3, 1.),
                 (8, 2., (False, True), 2, 1.), (8, 0., (), 5, 0.))
        for steps, distance, collisions, calls, length in cases:
            navigation = FakeNavigation(collision_sequence=collisions)
            model = NativePlanner(distance)
            with (self.subTest(steps=steps, distance=distance),
                  mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
                  mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 5)):
                row = native_rollout(self.record(), feature_config(), model, navigation, 0, replan_steps=steps)
                self.assertEqual((row["actions"], navigation.collision_calls), (5, 5))
                self.assertEqual((row["replans"], model.calls, navigation.route_calls), (calls, calls, calls))
                self.assertEqual(row["collision"], int(bool(collisions)))
                self.assertAlmostEqual(row["path_length_m"], length)

    def test_serial_evaluation_forwards_action_distance(self):
        navigation = FakeNavigation(reference_length=.1)
        model = NativePlanner()
        with mock.patch("scripts.evaluate_transfer.native_rollout", wraps=native_rollout) as rollout_spy:
            evaluate_native(model, feature_config(), [self.record()], navigation, [11],
                            action_distance_m=8., replan_steps=4)
        self.assertEqual(rollout_spy.call_args.kwargs["replan_steps"], 4)
        self.assertEqual(rollout_spy.call_args.kwargs["action_distance_m"], 8.)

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

        def fake_rollout(record, _config, _model, _navigation, _task_index, _seed,
                         *, action_distance_m, replan_steps):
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

    def test_parallel_evaluation_restores_canonical_order_and_streams_completion_rows(self):
        records = [{"sample_id": "first"}, {"sample_id": "second"}]
        seeds = [11, 23]
        args = SimpleNamespace(workers=2, val_manifest=None)
        seen_jobs = []

        class Pool:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def imap_unordered(self, worker, jobs, chunksize):
                self.assert_chunksize = chunksize
                seen_jobs.extend(jobs)
                for completed, job in enumerate(reversed(seen_jobs)):
                    if completed:
                        self.first_line_was_flushed = len(
                            (output / "per_task.jsonl").read_text().splitlines()) == completed
                    position, task_index, seed = job[1:4]
                    yield position, {"sample_id": records[task_index]["sample_id"],
                                     "inference_seed": seed, "included_in_denominator": True,
                                     "termination_reason": "success", "actions": 1}, float(position)

        class Context:
            def Pool(self, workers):
                self.workers = workers
                return pool

        pool = Pool()
        context = Context()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            with (mock.patch("scripts.evaluate_transfer.multiprocessing.get_context", return_value=context),
                  mock.patch("scripts.evaluate_transfer.aggregate", return_value={"spl": 1.})):
                rows, metrics = evaluate_native_parallel(args, records, seeds, output)
            written = [json.loads(line) for line in (output / "per_task.jsonl").read_text().splitlines()]

        self.assertEqual(context.workers, 2)
        self.assertEqual(pool.assert_chunksize, 1)
        self.assertEqual([(job[2], job[3]) for job in seen_jobs], [(0, 11), (1, 11), (0, 23), (1, 23)])
        self.assertEqual([(row["sample_id"], row["inference_seed"]) for row in rows],
                         [(record["sample_id"], seed) for seed in seeds for record in records])
        self.assertEqual([(row["sample_id"], row["inference_seed"]) for row in written],
                         [("second", 23), ("first", 23), ("second", 11), ("first", 11)])
        self.assertTrue(pool.first_line_was_flushed)
        self.assertTrue(all("task_index" in row and "elapsed_s" in row for row in written))
        self.assertEqual(metrics, {"spl": 1.})

    def test_parallel_worker_matches_native_rollout_and_preserves_task_seed(self):
        record = self.record()
        record["goal_xy_nwu"] = [20., -1.]
        args = SimpleNamespace(args="unused", device="cpu", checkpoint="unused",
                               checkpoint_weights="model", prototype_routing=None, map_root="unused",
                               action_distance_m=.25, replan_steps=4)
        config = feature_config()
        model = NativePlanner(distance=9.)
        global_context = (model, config, FakeNavigation())
        module = __import__("scripts.evaluate_transfer", fromlist=["_native_worker_context"])
        previous = module._native_worker_context
        module._native_worker_context = global_context
        manual_seed = torch.manual_seed
        try:
            with (mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features),
                  mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 5),
                  mock.patch("torch.manual_seed", wraps=manual_seed) as seed_spy):
                direct = native_rollout(record, config, model, FakeNavigation(), 7, 29,
                                        action_distance_m=.25, replan_steps=4)
                seed_spy.reset_mock()
                position, parallel, _elapsed = _native_rollout_worker((args, 3, 7, 29, record))
                self.assertEqual([call.args[0] for call in seed_spy.call_args_list],
                                 [29 + 7 * 100, 29 + 7 * 100 + 4])
        finally:
            module._native_worker_context = previous

        self.assertEqual(position, 3)
        self.assertEqual(parallel["inference_seed"], 29)
        self.assertAlmostEqual(parallel["path_length_m"], 1.25, places=5)
        self.assertEqual({key: value for key, value in parallel.items() if key != "mean_inference_s"},
                         {**{key: value for key, value in direct.items() if key != "mean_inference_s"},
                          "inference_seed": 29})

    def test_parallel_worker_passes_prototype_domain_when_loading_model(self):
        args = SimpleNamespace(args="args.json", device="cpu", checkpoint="model.pt",
                               checkpoint_weights="model", prototype_routing=None,
                               prototype_domain="car", map_root="map", action_distance_m=8., replan_steps=1)
        model = NativePlanner()
        navigation = FakeNavigation()
        module = __import__("scripts.evaluate_transfer", fromlist=["_native_worker_context"])
        previous = module._native_worker_context
        module._native_worker_context = None
        try:
            with (mock.patch("utils.config.Config", return_value=feature_config()),
                  mock.patch("scripts.evaluate_transfer.Path.read_text", return_value="{}"),
                  mock.patch("scripts.evaluate_transfer.json.loads", return_value={}),
                  mock.patch("scripts.evaluate_transfer.load_navigation_planner", return_value=model) as load,
                  mock.patch("scripts.evaluate_transfer.NavigationMap", return_value=navigation),
                  mock.patch("scripts.evaluate_transfer.validate_native_map"),
                  mock.patch("scripts.evaluate_transfer.native_rollout", return_value={
                      "sample_id": "sample", "inference_seed": 11,
                      "included_in_denominator": True})):
                _native_rollout_worker((args, 0, 0, 11, {"sample_id": "sample"}))
            self.assertEqual(load.call_args.args[-1], "car")
        finally:
            module._native_worker_context = previous

    def test_single_worker_legacy_cli_does_not_require_a_prototype_domain(self):
        from scripts.evaluate_transfer import main

        config = feature_config()
        config.planner = "dp"
        with tempfile.TemporaryDirectory() as folder:
            args_path = Path(folder) / "args.json"
            args_path.write_text("{}")
            output = Path(folder) / "output"
            argv = ["evaluate_transfer", "--args", str(args_path), "--checkpoint", "unused.pt",
                    "--checkpoint-weights", "model", "--test-manifest", "unused.jsonl",
                    "--scenario-root", "unused", "--map-root", "unused", "--device", "cpu",
                    "--output", str(output)]
            row = {"sample_id": "sample", "included_in_denominator": True}
            with (mock.patch("sys.argv", argv),
                  mock.patch("utils.config.Config", return_value=config),
                  mock.patch("scripts.evaluate_transfer.load_native_tasks", return_value=[row]),
                  mock.patch("scripts.evaluate_transfer.load_navigation_planner", return_value=NativePlanner()) as load,
                  mock.patch("scripts.evaluate_transfer.NavigationMap", return_value=FakeNavigation()),
                  mock.patch("scripts.evaluate_transfer.validate_native_map"),
                  mock.patch("scripts.evaluate_transfer.evaluate_native", return_value=([row], {"spl": 1.}))):
                main()
            self.assertIsNone(load.call_args.args[-1])
            summary = json.loads((output / "summary.json").read_text())
            self.assertNotIn("prototype_domain", summary)
            self.assertNotIn("prototype_domain", summary["arguments"])

    def test_parallel_pool_worker_errors_propagate(self):
        args = SimpleNamespace(workers=1, val_manifest=None)
        pool = mock.MagicMock()
        context = mock.MagicMock()
        context.Pool.return_value.__enter__.return_value = pool
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch("scripts.evaluate_transfer.multiprocessing.get_context", return_value=context):
                # A pool iterator raises in the parent when a worker fails; it must not be converted to a row.
                pool.imap_unordered.return_value = self._raise_worker_error()
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    evaluate_native_parallel(args, [self.record()], [11], Path(folder))
        context.Pool.return_value.__exit__.assert_called_once()

    @staticmethod
    def _raise_worker_error():
        raise RuntimeError("worker failed")
        yield


if __name__ == "__main__":
    unittest.main()
