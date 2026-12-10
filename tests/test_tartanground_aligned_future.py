import unittest

import numpy as np

from datasets.tartanground.aligned_future import aligned_future
from evaluation.native_navigation import local_xy


class AlignedFutureTests(unittest.TestCase):
    def test_rotates_world_xy_into_body_frame(self):
        origin = np.array([4.0, -3.0])
        heading = np.pi / 2
        poses = np.array([[4.0, -2.0, heading]])

        future, valid_mask = aligned_future(poses, origin, heading)

        np.testing.assert_allclose(future[0], [1.0, 0.0, 0.0], atol=1e-6)
        self.assertEqual(future.shape, (80, 3))
        self.assertEqual(future.dtype, np.float32)
        self.assertEqual(valid_mask.dtype, np.bool_)

    def test_wraps_yaw_across_pi(self):
        heading = np.pi - 0.05
        poses = np.array([[1.0, 2.0, -np.pi + 0.05]])

        future, _ = aligned_future(poses, np.zeros(2), heading)

        self.assertAlmostEqual(float(future[0, 2]), 0.1, places=5)

    def test_truncates_to_80_and_short_future_is_zero_padded(self):
        long_poses = np.arange(83 * 3, dtype=np.float64).reshape(83, 3)
        long_future, long_mask = aligned_future(long_poses, np.zeros(2), 0.0)
        self.assertTrue(long_mask.all())
        np.testing.assert_array_equal(long_future[:, :2], long_poses[:80, :2].astype(np.float32))
        delta = long_poses[:80, 2]
        np.testing.assert_allclose(long_future[:, 2], np.arctan2(np.sin(delta), np.cos(delta)), atol=1e-6)

        short_future, short_mask = aligned_future(np.ones((3, 3)), np.zeros(2), 0.0)
        np.testing.assert_array_equal(short_mask, [True, True, True] + [False] * 77)
        np.testing.assert_array_equal(short_future[:3], np.ones((3, 3), dtype=np.float32))
        np.testing.assert_array_equal(short_future[3:], np.zeros((77, 3), dtype=np.float32))

    def test_body_frame_round_trips_to_world(self):
        origin = np.array([2.0, -1.0])
        heading = -0.7
        poses = np.array([[3.2, 4.1, 2.4]])

        future, _ = aligned_future(poses, origin, heading)
        c, s = np.cos(heading), np.sin(heading)
        world_xy = future[0, :2] @ np.array([[c, s], [-s, c]]) + origin

        np.testing.assert_allclose(world_xy, poses[0, :2], atol=1e-6)
        np.testing.assert_allclose(
            local_xy(poses[:, :2], origin, heading)[0], future[0, :2], atol=1e-6)

    def test_rejects_invalid_pose_and_anchor_inputs(self):
        for poses in ([], np.zeros((2, 2)), np.array([[0.0, np.nan, 0.0]])):
            with self.subTest(poses=poses), self.assertRaises(ValueError):
                aligned_future(poses, np.zeros(2), 0.0)
        with self.assertRaises(ValueError):
            aligned_future(np.zeros((1, 3)), [0.0, np.inf], 0.0)
        with self.assertRaises(ValueError):
            aligned_future(np.zeros((1, 3)), np.zeros(2), [0.0])


if __name__ == "__main__":
    unittest.main()
