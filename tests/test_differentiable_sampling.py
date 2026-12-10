import unittest

import torch

from models.diffusion.sampling import dpm_sampler
import models.diffusion.dpm_solver_pytorch as dpm
from models.diffusion.planner import Diffusion_Planner
from models.diffusion.dp_prototype import DPPrototypePlanner
from tests import test_hdp


class LinearXStart(torch.nn.Module):
    model_type = "x_start"

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.2))
        self.calls = 0

    def forward(self, x, t):
        self.calls += 1
        return self.scale * x + 0.1


class DifferentiableSamplingTests(unittest.TestCase):
    def test_terminal_denoising_controls_nfe_and_matches_solver_without_endpoint(self):
        model = LinearXStart()
        noise = torch.randn(2, 5, 4)
        dpm_sampler(model, noise, diffusion_steps=3)
        self.assertEqual(model.calls, 4)

        model.calls = 0
        no_terminal = dpm_sampler(model, noise, diffusion_steps=3, denoise_to_zero=False)
        self.assertEqual(model.calls, 3)
        model.calls = 0
        schedule = dpm.NoiseScheduleVP(schedule="linear")
        wrapped = dpm.model_wrapper(model, schedule, model_type=model.model_type)
        reference_solver = dpm.DPM_Solver(wrapped, schedule, algorithm_type="dpmsolver++")
        reference = reference_solver.sample(noise, steps=3, order=2, skip_type="logSNR",
                                           method="multistep", denoise_to_zero=False, with_grad=False)
        self.assertEqual(model.calls, 3)
        torch.testing.assert_close(no_terminal, reference)

    def test_direct_prediction_is_one_nfe_and_differentiable(self):
        model = LinearXStart()
        noise = torch.randn(2, 5, 4, requires_grad=True)
        sample = dpm_sampler(model, noise, direct_prediction=True, denoise_to_zero=False, with_grad=True)
        self.assertEqual(model.calls, 1)
        torch.testing.assert_close(sample, model.scale * noise + 0.1, rtol=1e-5, atol=1e-6)
        sample.square().mean().backward()
        self.assertTrue(torch.isfinite(model.scale.grad))
        self.assertNotEqual(float(model.scale.grad), 0.0)
        self.assertTrue(torch.isfinite(noise.grad).all())
        self.assertTrue(torch.count_nonzero(noise.grad))

        model.calls = 0
        default = dpm_sampler(model, noise, direct_prediction=True, denoise_to_zero=False)
        self.assertEqual(model.calls, 1)
        self.assertFalse(default.requires_grad)
        torch.testing.assert_close(default, sample.detach())

    def test_direct_prediction_preserves_current_state(self):
        model = LinearXStart()
        seen = {}
        current = torch.tensor([[[0.4, -0.2, 1., 0.]]])

        def correct(x, t, step):
            seen["time"] = t
            seen["step"] = step
            return torch.cat((current, x[:, 1:]), dim=1)

        sample = dpm_sampler(model, torch.zeros(1, 2, 4), direct_prediction=True,
                             denoise_to_zero=False, dpm_solver_params={"correcting_xt_fn": correct})
        self.assertEqual(seen["step"], 1)
        torch.testing.assert_close(seen["time"], torch.zeros_like(seen["time"]))
        self.assertEqual(model.calls, 1)
        torch.testing.assert_close(sample[:, :1], current)
        torch.testing.assert_close(sample[:, 1:], torch.full_like(sample[:, 1:], 0.1))

    def test_direct_prediction_rejects_unsupported_options(self):
        class EpsilonModel(LinearXStart):
            model_type = "noise"

        with self.assertRaisesRegex(ValueError, "x_start"):
            dpm_sampler(LinearXStart(), torch.zeros(1, 2, 4), direct_prediction=True)
        with self.assertRaisesRegex(ValueError, "unguided"):
            dpm_sampler(LinearXStart(), torch.zeros(1, 2, 4), direct_prediction=True,
                        denoise_to_zero=False, model_wrapper_params={"guidance_type": "classifier"})
        with self.assertRaisesRegex(ValueError, "x_start"):
            dpm_sampler(EpsilonModel(), torch.zeros(1, 2, 4), direct_prediction=True,
                        denoise_to_zero=False)
        with self.assertRaisesRegex(ValueError, "unguided"):
            dpm_sampler(LinearXStart(), torch.zeros(1, 2, 4), direct_prediction=True,
                        denoise_to_zero=False, sample_params={"t_end": 0.5})

    def test_dp_and_prototype_sampling_modes_reach_sampler(self):
        fixture = test_hdp.HDPTests()
        for planner_type in ("dp", "prototype"):
            for mode, expected_nfe in (("dpm", 10), ("direct", 1)):
                with self.subTest(planner=planner_type, mode=mode):
                    config = fixture._config("dp")
                    config.dp_sampling_mode = mode
                    config.prototype_count = 2
                    model = (Diffusion_Planner(config) if planner_type == "dp"
                             else DPPrototypePlanner(config)).eval()
                    inputs = {key: value[:1] for key, value in fixture._inputs().items()}
                    noise = torch.zeros(1, 1 + model.decoder.decoder._predicted_neighbor_num, 12, 4)
                    calls = []
                    handle = model.decoder.decoder.dit.register_forward_hook(lambda *args: calls.append(1))
                    try:
                        model.sample(inputs, noise)
                    finally:
                        handle.remove()
                    self.assertEqual(len(calls), expected_nfe)

    def test_grad_opt_in_matches_default_and_reaches_model(self):
        model = LinearXStart()
        noise = torch.randn(2, 5, 4)
        kwargs = {"diffusion_steps": 3}

        default_sample = dpm_sampler(model, noise, **kwargs)
        grad_sample = dpm_sampler(model, noise, with_grad=True, **kwargs)

        self.assertFalse(default_sample.requires_grad)
        self.assertTrue(grad_sample.requires_grad)
        torch.testing.assert_close(grad_sample.detach(), default_sample)
        grad_sample.square().mean().backward()
        self.assertIsNotNone(model.scale.grad)
        self.assertTrue(torch.isfinite(model.scale.grad))
        self.assertNotEqual(float(model.scale.grad), 0.0)

    def test_hdp_planner_sampling_backpropagates_through_solver(self):
        fixture = test_hdp.HDPTests()
        model = Diffusion_Planner(fixture._config()).eval()
        inputs = {key: value[:1] for key, value in fixture._inputs().items()}
        noise = torch.randn(1, 12, 4) * 0.1

        default_sample = model.sample(inputs, noise)
        with torch.no_grad():
            grad_sample = model.sample(inputs, noise, with_grad=True)

        self.assertEqual(tuple(grad_sample.shape), (1, 1, 12, 4))
        self.assertFalse(default_sample.requires_grad)
        self.assertTrue(grad_sample.requires_grad)
        torch.testing.assert_close(grad_sample.detach(), default_sample)
        grad_sample.square().mean().backward()
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertTrue(any(torch.count_nonzero(grad) for grad in grads))
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)
                            for p in model.encoder.parameters()))

    def test_dp_planner_sampling_matches_forward_and_backpropagates(self):
        fixture = test_hdp.HDPTests()
        model = Diffusion_Planner(fixture._config("dp")).eval()
        inputs = {key: value[:1] for key, value in fixture._inputs().items()}
        noise_shape = (1, 1 + model.decoder.decoder._predicted_neighbor_num, 12, 4)
        rng_state = torch.get_rng_state()
        try:
            torch.manual_seed(19)
            _, forward_outputs = model(inputs)
            torch.manual_seed(19)
            noise = torch.randn(noise_shape) * 0.5
            torch.manual_seed(19)
            default_sample = model.sample(inputs, noise)
            sampling_rng_state = torch.get_rng_state()
            with torch.no_grad():
                grad_sample = model.sample(inputs, noise, with_grad=True)
            torch.testing.assert_close(torch.get_rng_state(), sampling_rng_state)
            torch.testing.assert_close(default_sample, forward_outputs["prediction"])
            with self.assertRaises(ValueError):
                model.sample(inputs, torch.zeros(1, 12, 4))
        finally:
            torch.set_rng_state(rng_state)

        self.assertEqual(tuple(grad_sample.shape), noise_shape)
        self.assertFalse(default_sample.requires_grad)
        self.assertTrue(grad_sample.requires_grad)
        torch.testing.assert_close(grad_sample.detach(), default_sample)
        # DP initializes the final projection and AdaLN modulation to zero.
        for block in model.decoder.decoder.dit.blocks:
            torch.nn.init.constant_(block.adaLN_modulation[-1].weight, 0.01)
            torch.nn.init.constant_(block.adaLN_modulation[-1].bias, 0.01)
        torch.nn.init.constant_(model.decoder.decoder.dit.final_layer.adaLN_modulation[-1].weight, 0.01)
        torch.nn.init.constant_(model.decoder.decoder.dit.final_layer.adaLN_modulation[-1].bias, 0.01)
        torch.nn.init.constant_(model.decoder.decoder.dit.final_layer.proj[-1].weight, 0.01)
        grad_sample = model.sample(inputs, noise, with_grad=True)
        grad_sample.square().mean().backward()
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertTrue(any(torch.count_nonzero(grad) for grad in grads))
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)
                            for p in model.encoder.parameters()))
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)
                            for p in model.decoder.parameters()))


if __name__ == "__main__":
    unittest.main()
