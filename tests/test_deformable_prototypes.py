import copy
import json
import math
import os
import tempfile
from datetime import timedelta
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from engine.dp_prototype_training import PairedTrainingLoss
from models.diffusion.dp_prototype import DPPrototypePlanner
from engine.checkpoint import load_pretrained
from tests import test_hdp


def _deformable_ddp_worker(rank, init_file, output_dir, initial_state):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4,
                            timeout=timedelta(seconds=120))
    try:
        fixture = DeformablePrototypeTests()
        torch.manual_seed(19)
        model = fixture._model().eval()
        model.load_state_dict(initial_state, strict=True)
        loss_fn = PairedTrainingLoss(model, "templates")
        wrapped = DistributedDataParallel(loss_fn, find_unused_parameters=True, broadcast_buffers=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.zero_grad(set_to_none=True)

        # First batch has one pair on every rank. The tail has one global pair on rank 0.
        batches = [(True, 5 + rank), (rank == 0, 17 if rank == 0 else 0)]
        for batch_index, (is_active, target_value) in enumerate(batches):
            inputs = fixture._inputs()
            target = torch.full((1, 12, 4), float(target_value) / 20)
            mask = torch.ones(1, 12, dtype=torch.bool)
            car, dog = (inputs, target, mask), (inputs, target * 0.7 + 0.1, mask)
            generator = torch.Generator().manual_seed(100 + target_value)
            noises = (torch.randn(1, 10, 12, 4, generator=generator) * 0.5,
                      torch.randn(1, 10, 12, 4, generator=generator) * 0.5)
            posterior = torch.tensor([0.5, 0.5])
            loss, _ = wrapped(car, dog, noises, posterior)
            # DDP averages over four ranks; 4/5 makes accumulated gradients the mean of 5 pairs.
            (loss * (4 / 5 if is_active else 0.)).backward()
        optimizer.step()
        if rank == 0:
            torch.save({"grad": {name: p.grad.detach().cpu() if p.grad is not None else None
                                  for name, p in model.named_parameters()},
                        "state": {name: value.detach().cpu() for name, value in model.state_dict().items()}},
                       Path(output_dir) / "ddp.pt")
    finally:
        dist.destroy_process_group()


class DeformablePrototypeTests(unittest.TestCase):
    def _model(self, mode="deformable", rank=2, modes=3):
        config = test_hdp.HDPTests()._config("dp")
        config.planner = "dp_prototype"
        config.prototype_count = 2
        config.dp_sampling_mode = "direct"
        config.prototype_mode = mode
        config.deformation_rank = rank
        config.prototype_basis_size = modes
        return DPPrototypePlanner(config)

    def _inputs(self):
        return {key: value[:1] for key, value in test_hdp.HDPTests()._inputs().items()}

    def test_direct_forward_once_and_gradients_reach_geometry_head_and_dp(self):
        model = self._model().eval()
        calls = []
        handle = model.decoder.decoder.dit.register_forward_hook(lambda *args: calls.append(1))
        try:
            pred = model.template_predictions(self._inputs(), torch.tensor([0]),
                                               torch.zeros(1, model.predicted_neighbor_num, 12, 4), True)
        finally:
            handle.remove()
        self.assertEqual(len(calls), 1)
        self.assertEqual(tuple(pred.shape), (1, 1 + model.predicted_neighbor_num, 12, 4))
        pred.square().mean().backward()
        for parameter in (model.noise_templates, model.deformation_basis,
                          model.parameter_head.weight, model.decoder.decoder.dit.final_layer.proj[-1].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        with torch.no_grad():
            output = model.template_predictions(self._inputs(), torch.tensor([0]),
                                                torch.zeros(1, model.predicted_neighbor_num, 12, 4))
        self.assertFalse(output.requires_grad)

    def test_geometry_rotation_scale_deformation_preserve_heading_and_neighbors(self):
        model = self._model().eval()
        model.noise_templates.data.zero_()
        model.deformation_basis.data.zero_()
        prediction = torch.zeros(1, 1 + model.predicted_neighbor_num, 12, 4)
        prediction[:, 0, :, 0] = 1
        prediction[:, 0, :, 2] = 0.3
        prediction[:, 0, :, 3] = 0.7
        prediction[:, 1:] = 4
        with torch.no_grad():
            model.parameter_head.weight.zero_()
            model.parameter_head.bias.zero_()
            model.parameter_head.bias[0] = math.pi / 2
            model.parameter_head.bias[1] = math.log(2)
        seen = []
        model.sample = lambda inputs, noise, with_grad=False: (seen.append(noise.detach().clone()) or prediction)
        neighbors = torch.zeros(1, model.predicted_neighbor_num, 12, 4)
        got = model.template_predictions(self._inputs(), torch.tensor([0]), neighbors)
        torch.testing.assert_close(got[0, 0, :, 0], torch.zeros(12), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got[0, 0, :, 1], 2 * model.phase)
        torch.testing.assert_close(got[0, 0, :, 2:], prediction[0, 0, :, 2:])
        torch.testing.assert_close(got[0, 1], prediction[0, 1])
        self.assertEqual(len(seen), 1)
        # A coefficient changes the trajectory by the corresponding smooth basis field.
        model.deformation_basis.data[0, 0, :, 0] = 1
        with torch.no_grad():
            model.parameter_head.bias[0] = 0
            model.parameter_head.bias[1] = 0
            model.parameter_head.bias[2] = 1
        deformed = model.template_predictions(self._inputs(), torch.tensor([0]), neighbors)
        expected = model.phase + model.smooth_basis[:, :3].sum(-1)
        torch.testing.assert_close(deformed[0, 0, :, 0], expected)

    def test_default_noise_state_keys_and_rng_compatibility(self):
        config = test_hdp.HDPTests()._config("dp")
        config.prototype_count = 2
        config.dp_sampling_mode = "direct"
        torch.manual_seed(91)
        old = DPPrototypePlanner(config)
        expected_next = torch.rand(3)
        config.prototype_mode = "deformable"
        config.deformation_rank, config.prototype_basis_size = 2, 3
        torch.manual_seed(91)
        new = DPPrototypePlanner(config)
        actual_next = torch.rand(3)
        self.assertEqual(set(old.state_dict()), set(new.state_dict()) - {
            "deformation_basis", "phase", "smooth_basis", "parameter_head.weight", "parameter_head.bias"})
        torch.testing.assert_close(old.noise_templates[:, :3, :2] * 0.1, new.noise_templates)
        torch.testing.assert_close(old.router.weight, new.router.weight)
        torch.testing.assert_close(expected_next, actual_next)
        config.prototype_mode = "noise"
        torch.manual_seed(91)
        explicit_noise = DPPrototypePlanner(config)
        for key, value in old.state_dict().items():
            torch.testing.assert_close(explicit_noise.state_dict()[key], value, rtol=0, atol=0)

    def test_checkpoint_roundtrip_is_strict_and_geometry_args_must_match(self):
        model = self._model()
        args = {"planner": "dp_prototype", "diffusion_model_type": "x_start", "future_len": 12,
                "prototype_count": 2, "prototype_mode": "deformable", "deformation_rank": 2,
                "prototype_basis_size": 3, "dp_sampling_mode": "direct"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"model": model.state_dict(), "model_args": args}, path)
            restored = self._model()
            load_pretrained(restored, path, "model", args)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value)
            wrong = dict(args, deformation_rank=1)
            with self.assertRaises((ValueError, RuntimeError)):
                load_pretrained(self._model(rank=1), path, "model", wrong)

    def test_invalid_mode_sampling_and_basis(self):
        config = test_hdp.HDPTests()._config("dp")
        config.prototype_count = 2
        config.prototype_mode = "deformable"
        config.dp_sampling_mode = "dpm"
        config.deformation_rank, config.prototype_basis_size = 2, 3
        with self.assertRaisesRegex(ValueError, "direct"):
            DPPrototypePlanner(config)
        config.dp_sampling_mode = "direct"
        config.deformation_rank = 7
        with self.assertRaisesRegex(ValueError, "basis size"):
            DPPrototypePlanner(config)

    def test_router_stage_freezes_geometry_but_trains_router_features(self):
        model = self._model().eval()
        model.requires_grad_(True)
        inputs = self._inputs()
        car = (inputs, torch.zeros(1, 12, 4), torch.ones(1, 12, dtype=torch.bool))
        dog = (inputs, torch.ones(1, 12, 4), torch.ones(1, 12, dtype=torch.bool))
        loss_fn = PairedTrainingLoss(model, "router", train_features=True)
        loss, _ = loss_fn(car, dog, (None, None), torch.tensor([0.5, 0.5]))
        loss.backward()
        self.assertIsNotNone(model.router.weight.grad)
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))
        self.assertIsNone(model.noise_templates.grad)
        self.assertIsNone(model.deformation_basis.grad)
        self.assertIsNone(model.parameter_head.weight.grad)

    def test_four_rank_gloo_templates_match_serial_mean_and_adam_update(self):
        import torch.multiprocessing as mp

        torch.set_num_threads(1)
        torch.manual_seed(19)
        reference = self._model().eval()
        initial_state = {key: value.detach().cpu().clone() for key, value in reference.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            init_file = str(Path(directory) / "gloo_init")
            context = mp.get_context("spawn")
            processes = [context.Process(target=_deformable_ddp_worker,
                                         args=(rank, init_file, directory, initial_state))
                         for rank in range(4)]
            for process in processes:
                process.start()
            for process in processes:
                process.join(120)
                self.assertFalse(process.is_alive(), "Gloo worker timed out")
                self.assertEqual(process.exitcode, 0)
            distributed = torch.load(Path(directory) / "ddp.pt", map_location="cpu", weights_only=True)

        reference.load_state_dict(initial_state, strict=True)
        reference.zero_grad(set_to_none=True)
        loss_fn = PairedTrainingLoss(reference, "templates")
        for target_value in (5, 6, 7, 8, 17):
            inputs = self._inputs()
            target = torch.full((1, 12, 4), float(target_value) / 20)
            mask = torch.ones(1, 12, dtype=torch.bool)
            car, dog = (inputs, target, mask), (inputs, target * 0.7 + 0.1, mask)
            generator = torch.Generator().manual_seed(100 + target_value)
            noises = (torch.randn(1, 10, 12, 4, generator=generator) * 0.5,
                      torch.randn(1, 10, 12, 4, generator=generator) * 0.5)
            loss, _ = loss_fn(car, dog, noises, torch.tensor([0.5, 0.5]))
            (loss / 5).backward()
        for name, parameter in reference.named_parameters():
            if parameter.grad is None:
                self.assertIsNone(distributed["grad"][name])
            else:
                torch.testing.assert_close(distributed["grad"][name], parameter.grad, rtol=2e-4, atol=2e-6)
        optimizer = torch.optim.Adam(reference.parameters(), lr=1e-4)
        optimizer.step()
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(distributed["state"][name], value, rtol=2e-4, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
