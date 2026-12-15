import unittest
import random
from types import SimpleNamespace

import numpy as np
import torch

from scripts.evaluate_open_loop import (evaluate_open_loop_model, load_open_loop_tasks,
                                        summarize_rows, trajectory_errors)


class FakeOpenLoopDataset:
    files = np.asarray([b"ModularNeighborhood_task_b.npz", b"ModularNeighborhood_task_a.npz"])

    def __len__(self):
        return 2

    def __getitem__(self, index):
        inputs = {"offset": torch.tensor(float(2 - index))}
        target = torch.zeros((3, 4))
        mask = torch.tensor([True, True, False])
        return inputs, target, mask, self.files[index].decode()


class FakeOpenLoopModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))
        self.fail = fail
        self.training_during_forward = []
        self.random_draws = []

    def forward(self, inputs):
        self.training_during_forward.append(self.training)
        self.random_draws.append(torch.rand(()).item())
        if self.fail:
            raise RuntimeError("fake inference failure")
        prediction = torch.zeros((1, 1, 3, 4))
        prediction[..., 0] = inputs["offset"].reshape(1, 1, 1)
        prediction[..., 2, 0] = 100.
        return {}, {"prediction": prediction}


def _config():
    return SimpleNamespace(observation_normalizer=lambda inputs: inputs)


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
        self.assertEqual(result, {"count": 2, "ade_m": 6.0, "fde_m": 8.0, "score": 7.0})

    def test_task_loading_requires_complete_validation_coverage(self):
        dataset = FakeOpenLoopDataset()
        tasks = [{"sample_id": "task_a"}, {"sample_id": "task_b"}, {"sample_id": "task_c"}]
        indices, identities = load_open_loop_tasks(dataset, tasks)
        self.assertEqual(indices, {"task_a": 0, "task_b": 1, "task_c": 2})
        self.assertEqual(identities, ["task_b", "task_a"])
        with self.assertRaisesRegex(ValueError, "task_c"):
            load_open_loop_tasks(dataset, tasks, require_complete=True)

    def test_model_evaluation_uses_manifest_seed_and_mask_and_restores_state(self):
        dataset = FakeOpenLoopDataset()
        indices, identities = load_open_loop_tasks(
            dataset, [{"sample_id": "task_a"}, {"sample_id": "task_b"}], require_complete=True)
        model = FakeOpenLoopModel().train()
        random.seed(31)
        np.random.seed(32)
        torch.manual_seed(33)
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()

        rows, summary, arrays = evaluate_open_loop_model(model, _config(), dataset, indices, identities)

        self.assertEqual([row["original_task_index"] for row in rows], [1, 0])
        self.assertEqual([row["seed"] for row in rows], [10100, 10000])
        self.assertEqual([row["npz"] for row in rows],
                         ["ModularNeighborhood_task_b.npz", "ModularNeighborhood_task_a.npz"])
        expected_draws = []
        for seed in (10100, 10000):
            generator = torch.Generator().manual_seed(seed)
            expected_draws.append(torch.rand((), generator=generator).item())
        np.testing.assert_allclose(model.random_draws, expected_draws)
        self.assertEqual(model.training_during_forward, [False, False])
        self.assertTrue(model.training)
        self.assertEqual([row["ade_m"] for row in rows], [2., 1.])
        self.assertEqual([row["fde_m"] for row in rows], [2., 1.])
        self.assertEqual(summary["all_valid_horizons"],
                         {"count": 2, "ade_m": 1.5, "fde_m": 1.5, "score": 1.5})
        self.assertEqual(set(summary), {"all_valid_horizons", "valid_frame_counts",
                                        "valid_frame_total", "elapsed_s"})
        self.assertEqual(arrays["sample_id"].tolist(), identities)
        self.assertEqual(arrays["mask"].tolist(), [[True, True, False], [True, True, False]])
        self.assertEqual(random.getstate(), python_state)
        actual_numpy_state = np.random.get_state()
        self.assertEqual(actual_numpy_state[0], numpy_state[0])
        np.testing.assert_array_equal(actual_numpy_state[1], numpy_state[1])
        self.assertEqual(actual_numpy_state[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_model_mode_and_rng_restore_when_inference_raises(self):
        dataset = FakeOpenLoopDataset()
        indices, identities = load_open_loop_tasks(
            dataset, [{"sample_id": "task_a"}, {"sample_id": "task_b"}], require_complete=True)
        model = FakeOpenLoopModel(fail=True).train()
        random.seed(41)
        np.random.seed(42)
        torch.manual_seed(43)
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()

        with self.assertRaisesRegex(RuntimeError, "fake inference failure"):
            evaluate_open_loop_model(model, _config(), dataset, indices, identities)

        self.assertTrue(model.training)
        self.assertEqual(random.getstate(), python_state)
        actual_numpy_state = np.random.get_state()
        self.assertEqual(actual_numpy_state[0], numpy_state[0])
        np.testing.assert_array_equal(actual_numpy_state[1], numpy_state[1])
        self.assertEqual(actual_numpy_state[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_empty_mask_and_nonfinite_prediction_fail(self):
        target = np.zeros((2, 2))
        with self.assertRaises(ValueError):
            trajectory_errors(np.zeros((2, 2)), target, np.array([False, False]))
        with self.assertRaises(ValueError):
            trajectory_errors(np.array([[np.nan, 0.0], [1.0, 0.0]]), target,
                              np.array([True, True]))


if __name__ == "__main__":
    unittest.main()
