import unittest
from types import SimpleNamespace

import torch

from engine.direction_alignment import alignment_loss, directional_mmd, direction_factors


class DirectionAlignmentTests(unittest.TestCase):
    def test_direction_factors_use_each_horizon_and_task_frame(self):
        trajectories = torch.zeros(2, 1, 3, 4)
        trajectories[0, 0, :, :2] = torch.tensor([[1., 0.], [0., 2.], [9., 9.]])
        trajectories[1, 0, :, :2] = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])
        result = direction_factors(trajectories, torch.tensor([2, 1]), torch.tensor([0., torch.pi / 2]))
        torch.testing.assert_close(result[0, 0], torch.tensor([0., 2 / (4.0001 ** .5)]))
        torch.testing.assert_close(result[1, 0], torch.zeros(2))

    def test_directional_mmd_properties_and_gradients(self):
        a = torch.tensor([[[0., 0.], [1., 0.], [0., 1.]]], requires_grad=True)
        b = torch.tensor([[[0.2, 0.], [1.2, 0.], [0., 1.2]]], requires_grad=True)
        loss = directional_mmd(a, b)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0)
        torch.testing.assert_close(directional_mmd(a, a), torch.tensor(0.))
        permuted = directional_mmd(a[:, [2, 0, 1]], b[:, [1, 2, 0]])
        torch.testing.assert_close(loss, permuted)
        torch.testing.assert_close(loss, directional_mmd(b, a))
        unequal = directional_mmd(a, b[:, :2])
        self.assertTrue(torch.isfinite(unequal))
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue(torch.isfinite(b.grad).all())
        self.assertGreater(float(a.grad.abs().sum()), 0)
        self.assertGreater(float(b.grad.abs().sum()), 0)

    class FakeModel(torch.nn.Module):
        def __init__(self, fail_on_call=None):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.3))
            self.decoder = SimpleNamespace(decoder=SimpleNamespace(_future_len=4, _predicted_neighbor_num=0))
            self.calls = []
            self.fail_on_call = fail_on_call

        def sample(self, inputs, initial_noise, with_grad=False):
            self.calls.append((inputs, initial_noise))
            if self.fail_on_call == len(self.calls):
                raise RuntimeError("sampling failed")
            self.assert_grad = with_grad
            offset = inputs["condition"][:, None, None, None]
            xy = initial_noise[..., :2] + self.weight * offset
            return torch.cat((xy, initial_noise[..., 2:]), dim=-1)

    @staticmethod
    def _inputs(condition):
        batch = len(condition)
        return {
            "ego_current_state": torch.zeros(batch, 10),
            "condition": torch.tensor(condition, dtype=torch.float32),
        }

    def test_alignment_samples_both_ends_with_independent_reproducible_noise_and_gradients(self):
        model = self.FakeModel().train()
        dog, car = self._inputs([0., 0.]), self._inputs([2., 2.])

        def run(seed):
            model.calls.clear()
            generator = torch.Generator().manual_seed(seed)
            loss = alignment_loss(
                model, dog, car, torch.tensor([2, 3]), torch.tensor([2, 3]),
                torch.zeros(2), torch.zeros(2), num_samples=3, generator=generator,
            )
            self.assertTrue(model.training)
            self.assertTrue(model.assert_grad)
            self.assertEqual(model.calls[0][0]["condition"].tolist(), [0., 0., 0., 0., 0., 0.])
            self.assertEqual(model.calls[1][0]["condition"].tolist(), [2., 2., 2., 2., 2., 2.])
            self.assertEqual(tuple(model.calls[0][1].shape), (6, 1, 4, 4))
            self.assertFalse(torch.equal(model.calls[0][1], model.calls[1][1]))
            return loss, [noise.detach().clone() for _, noise in model.calls]

        loss, noises = run(17)
        _, repeated_noises = run(17)
        torch.testing.assert_close(noises[0], repeated_noises[0])
        torch.testing.assert_close(noises[1], repeated_noises[1])
        loss.backward()
        self.assertIsNotNone(model.weight.grad)
        self.assertTrue(torch.isfinite(model.weight.grad))
        self.assertGreater(float(model.weight.grad.abs()), 0)

    def test_alignment_restores_mode_after_sampling_error(self):
        model = self.FakeModel(fail_on_call=2).eval()
        with self.assertRaisesRegex(RuntimeError, "sampling failed"):
            alignment_loss(
                model, self._inputs([0.]), self._inputs([1.]), torch.tensor([1]), torch.tensor([1]),
                torch.zeros(1), torch.zeros(1), num_samples=2, generator=torch.Generator().manual_seed(3),
            )
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
