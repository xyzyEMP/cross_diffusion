import json
import pickle
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from scripts.evaluate_transfer import load_native_tasks, native_rollout


class FakeNavigation:
    def __init__(self, collisions=()):
        self.collisions = list(collisions)
        self.checked_paths = []

    def reference_length(self, start, goal):
        return 0.0 if np.array_equal(start, goal) else 1.0

    def route(self, start, goal):
        return np.asarray([start, goal]), np.ones(2), {}

    def collides(self, points):
        self.checked_paths.append(np.asarray(points).copy())
        index = len(self.checked_paths) - 1
        return self.collisions[index] if index < len(self.collisions) else False


def fake_corridor_features(_route, _widths, _current, _yaw):
    return {"point_position": np.zeros((1, 3, 20, 2)), "point_vector": np.zeros((1, 3, 20, 2))}, {}


def feature_config():
    return SimpleNamespace(lane_num=4, route_num=4)


def rollout_record(goal):
    return {"sample_id": "gt", "episode_id": "anymal_P2013", "start_xy_nwu": np.zeros(2),
            "start_yaw_nwu": 0.0, "goal_xy_nwu": np.asarray(goal)}


class GroundTruthNavigationTests(unittest.TestCase):
    def test_replays_polyline_and_retries_collided_move_without_advancing(self):
        truth = np.asarray([[0., 0.], [.1, 0.], [.1, 0.], [.1, .1], [.3, .1], [.3, .3]])
        record = rollout_record(truth[-1])
        navigation = FakeNavigation(collisions=[True])
        with (mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 8),
              mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features)):
            row = native_rollout(record, feature_config(), None, navigation, 0,
                                 ground_truth_path=truth)

        self.assertEqual(row["termination_reason"], "success")
        self.assertEqual(row["actions"], 5)  # rejected MOVE, three accepted MOVEs, STOP
        np.testing.assert_allclose(navigation.checked_paths[0], navigation.checked_paths[1])
        self.assertTrue(np.any(np.all(np.isclose(navigation.checked_paths[0], [.1, 0.]), axis=1)))
        np.testing.assert_allclose(navigation.checked_paths[3][-1], truth[-1])

    def test_stop_uses_one_action_and_skips_route(self):
        record = rollout_record([.1, 0.])
        navigation = FakeNavigation()
        with (mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 1),
              mock.patch.object(navigation, "reference_length", return_value=.1),
              mock.patch.object(navigation, "route", side_effect=AssertionError("STOP must skip route"))):
            row = native_rollout(record, feature_config(), None, navigation, 0,
                                 ground_truth_path=np.asarray([[0., 0.], [.1, 0.]]))
        self.assertEqual((row["termination_reason"], row["actions"], row["success"]), ("success", 1, 1))
        self.assertEqual(navigation.checked_paths, [])

    def test_ground_truth_cursor_advances_by_action_distance(self):
        truth = np.asarray([[0., 0.], [.2, 0.], [.2, .02], [.2, .04], [.4, .04]])
        record = rollout_record(truth[-1])
        navigation = FakeNavigation()
        with (mock.patch("scripts.evaluate_transfer.MAX_ACTIONS", 2),
              mock.patch("scripts.evaluate_transfer.corridor_features", side_effect=fake_corridor_features)):
            row = native_rollout(record, feature_config(), None, navigation, 0,
                                 ground_truth_path=truth, action_distance_m=.2)

        self.assertEqual(row["termination_reason"], "timeout")
        np.testing.assert_allclose(navigation.checked_paths[0][-1], [.2, 0.])
        np.testing.assert_allclose(navigation.checked_paths[1][-1], [.36, .04])

    def test_rejects_invalid_ground_truth_endpoints_and_nonfinite_values(self):
        record = rollout_record([1., 0.])
        for path in (
            np.asarray([[.1, 0.], [1., 0.]]),
            np.asarray([[0., 0.], [.9, 0.]]),
            np.asarray([[0., 0.], [np.nan, 0.], [1., 0.]]),
        ):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "Ground-truth path"):
                    native_rollout(record, feature_config(), None, FakeNavigation(), 0,
                                   ground_truth_path=path)

    def _write_support_fixture(self, root):
        scenarios = {
            "P2011": [("dog_000431", 740, 801), ("dog_000433", 1117, 1178)],
            "P2000": [("dog_000446", 657, 737)],
            "P2006": [("dog_000466", 958, 1030), ("dog_000467", 1046, 1117)],
        }
        mapping = {}
        rows = []
        for platform, samples in scenarios.items():
            scenario_id = "anymal_" + platform
            name = f"sd_tartanground_1_{scenario_id}.pkl"
            mapping[name] = platform
            count = max(end for _, _, end in samples) + 2
            position = np.zeros((count, 3), dtype=float)
            position[:, 0] = np.arange(count) * .01
            state = {"position": position, "heading": np.zeros(count),
                     "valid": np.ones(count, dtype=bool)}
            folder = root / platform
            folder.mkdir()
            with (folder / name).open("wb") as stream:
                pickle.dump({"metadata": {"sdc_id": 1}, "tracks": {"1": {"state": state}}}, stream)
            for sample_id, current, end in samples:
                rows.append({"sample_id": sample_id, "source_pose":
                             f"/raw/Data_anymal/{platform}/pose_lcam_front.txt",
                             "current_step": current, "end_source_frame": end,
                             "goal_xy_nwu": position[end, :2].tolist()})
        with (root / "dataset_mapping.pkl").open("wb") as stream:
            pickle.dump(mapping, stream)
        manifest = root / "support.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return manifest, scenarios

    def test_loader_rejects_future_validity_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, _ = self._write_support_fixture(root)
            tasks = load_native_tasks(manifest, root, "support", with_ground_truth=True)
            self.assertEqual(len(tasks), 5)
            self.assertTrue(all(task["ground_truth_xy_nwu"].shape[0] ==
                                task["end_source_frame"] - task["current_step"] + 1 for task in tasks))

            scenario = root / "P2011" / "sd_tartanground_1_anymal_P2011.pkl"
            with scenario.open("rb") as stream:
                record = pickle.load(stream)
            record["tracks"]["1"]["state"]["valid"][800] = False
            with scenario.open("wb") as stream:
                pickle.dump(record, stream)
            with self.assertRaisesRegex(ValueError, "Ground truth must be valid"):
                load_native_tasks(manifest, root, "support", with_ground_truth=True)


if __name__ == "__main__":
    unittest.main()
