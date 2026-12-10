import unittest
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from datasets.head_tartan_transfer import FiveShotDogDataset, corridor_inputs, convert_npz_arrays
from datasets.paired_transfer_dataset import SUPPORT_HORIZONS


def config(lane_num=3, route_num=4):
    return SimpleNamespace(
        future_len=80,
        lane_len=20,
        route_len=20,
        lane_state_dim=12,
        route_state_dim=12,
        lane_num=lane_num,
        route_num=route_num,
        agent_num=2,
        time_len=21,
        agent_state_dim=11,
        static_objects_num=5,
        static_objects_state_dim=10,
    )


def arrays(segment_count=2, future_count=72):
    position = np.zeros((segment_count, 3, 20, 2), dtype=np.float32)
    vector = np.zeros_like(position)
    for segment in range(segment_count):
        position[segment, 0, :, 0] = segment + 1
        position[segment, 1, :, 1] = 2
        position[segment, 2, :, 1] = -3
        vector[segment, 0, :, 0] = 4
    target = np.arange(future_count * 4, dtype=np.float32).reshape(future_count, 4)
    return {
        "map.point_position": position,
        "map.point_vector": vector,
        "target": target,
        "task_frame_yaw": np.asarray(0.25, dtype=np.float32),
    }


class HeadTartanTransferTests(unittest.TestCase):
    def test_five_shot_dog_dataset_reads_only_fixed_dogs_and_masks_prefixes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for sample_id, horizon in SUPPORT_HORIZONS.items():
                np.savez(root / f"{sample_id}.npz", **arrays(future_count=horizon + 3))

            dataset = FiveShotDogDataset(root, config())
            self.assertEqual(dataset.support_ids, tuple(SUPPORT_HORIZONS))
            for sample_id, horizon in SUPPORT_HORIZONS.items():
                inputs, trajectory, valid_mask = dataset.get_sample(sample_id)
                self.assertEqual(set(inputs), set(corridor_inputs(
                    arrays()["map.point_position"], arrays()["map.point_vector"], config())))
                self.assertEqual(tuple(trajectory.shape), (80, 4))
                self.assertEqual(tuple(valid_mask.shape), (80,))
                self.assertTrue(valid_mask[:horizon].all())
                self.assertFalse(valid_mask[horizon:].any())
                self.assertTrue((valid_mask[1:] <= valid_mask[:-1]).all())

            epoch = dataset.sample_epoch(random.Random(47))
            repeated = dataset.sample_epoch(random.Random(47))
            expected = [row["dog_sample_id"] for row in epoch]
            self.assertEqual(expected, [row["dog_sample_id"] for row in repeated])
            self.assertEqual(set(expected), set(SUPPORT_HORIZONS))
            self.assertTrue(all(set(row) == {"dog_sample_id"} for row in epoch))

    def test_corridor_geometry_and_reference_zero_features(self):
        source = arrays()
        inputs = corridor_inputs(source["map.point_position"], source["map.point_vector"], config())
        np.testing.assert_array_equal(inputs["lanes"][0, :, :2], source["map.point_position"][0, 0])
        np.testing.assert_array_equal(inputs["lanes"][0, :, 2:4], source["map.point_vector"][0, 0])
        np.testing.assert_array_equal(inputs["lanes"][0, :, 4:6],
                                      source["map.point_position"][0, 1] - source["map.point_position"][0, 0])
        np.testing.assert_array_equal(inputs["lanes"][0, :, 6:8],
                                      source["map.point_position"][0, 2] - source["map.point_position"][0, 0])
        np.testing.assert_array_equal(inputs["lanes"][0, :, 11], np.ones(20, dtype=np.float32))
        np.testing.assert_array_equal(inputs["lanes"][0, :, 8:11], np.zeros((20, 3), dtype=np.float32))
        np.testing.assert_array_equal(inputs["route_lanes"][:2], inputs["lanes"][:2])
        np.testing.assert_array_equal(inputs["lanes"][2], np.zeros((20, 12), dtype=np.float32))
        np.testing.assert_array_equal(inputs["route_lanes"][2:], np.zeros((2, 20, 12), dtype=np.float32))
        np.testing.assert_array_equal(inputs["ego_current_state"], [0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        self.assertFalse(inputs["lanes_has_speed_limit"].any())
        self.assertFalse(inputs["route_lanes_has_speed_limit"].any())
        self.assertFalse(inputs["neighbor_agents_past"].any())
        self.assertFalse(inputs["static_objects"].any())

    def test_target_support_prefix_and_source_prefix(self):
        source = arrays(future_count=65)
        dog = convert_npz_arrays(source, config(), "dog_000431", support_horizon=61)
        np.testing.assert_array_equal(dog["trajectory"][:61], source["target"][:61])
        self.assertTrue(dog["valid_mask"][:61].all())
        self.assertFalse(dog["valid_mask"][61:].any())
        np.testing.assert_array_equal(dog["trajectory"][61:], np.zeros((19, 4), dtype=np.float32))

        source = arrays(future_count=72)
        car = convert_npz_arrays(source, config(), "car_000001")
        self.assertTrue(car["valid_mask"][:72].all())
        self.assertFalse(car["valid_mask"][72:].any())
        self.assertAlmostEqual(float(car["task_frame_yaw"]), 0.25)

    def test_rejects_missing_map_data_and_capacity_overflow(self):
        source = arrays()
        del source["map.point_vector"]
        with self.assertRaises(KeyError):
            convert_npz_arrays(source, config(), "car_000001")
        with self.assertRaisesRegex(ValueError, "capacity"):
            convert_npz_arrays(arrays(segment_count=2), config(lane_num=1, route_num=2), "car_000001")

    def test_rejects_source_future_longer_than_model_horizon(self):
        with self.assertRaisesRegex(ValueError, "refusing to clip"):
            convert_npz_arrays(arrays(future_count=81), config(), "car_000001")


if __name__ == "__main__":
    unittest.main()
