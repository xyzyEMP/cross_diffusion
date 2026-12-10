import unittest

import numpy as np

from scripts.evaluate_open_loop import summarize_rows, trajectory_errors


class OpenLoopMetricTests(unittest.TestCase):
    def test_padding_is_excluded_for_short_horizon(self):
        result = trajectory_errors(
            np.array([[1.0, 0.0], [3.0, 0.0], [100.0, 0.0]]),
            np.zeros((3, 2)),
            np.array([True, True, False]),
        )
        self.assertEqual(result, {"valid_frames": 2, "ade_m": 2.0, "fde_m": 3.0})

    def test_fde_uses_last_true_index(self):
        result = trajectory_errors(
            np.array([[1.0, 0.0], [100.0, 0.0], [4.0, 0.0]]),
            np.zeros((3, 2)),
            np.array([True, False, True]),
        )
        self.assertEqual(result, {"valid_frames": 2, "ade_m": 2.5, "fde_m": 4.0})

    def test_summary_weights_windows_equally(self):
        result = summarize_rows([
            {"ade_m": 2.0, "fde_m": 4.0},
            {"ade_m": 10.0, "fde_m": 12.0},
        ])
        self.assertEqual(result, {"count": 2, "ade_m": 6.0, "fde_m": 8.0})

    def test_empty_mask_and_nonfinite_prediction_fail(self):
        target = np.zeros((2, 2))
        with self.assertRaises(ValueError):
            trajectory_errors(np.zeros((2, 2)), target, np.array([False, False]))
        with self.assertRaises(ValueError):
            trajectory_errors(np.array([[np.nan, 0.0], [1.0, 0.0]]), target,
                              np.array([True, True]))


if __name__ == "__main__":
    unittest.main()
