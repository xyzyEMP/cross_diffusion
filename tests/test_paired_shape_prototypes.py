import math
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch

from datasets.transforms.trajectory_shape import P8_FORMAT, SHAPE_FORMAT
from engine.checkpoint import load_pretrained
from engine.dp_prototype_training import (
    PairedShapeTrainingLoss,
    ShapeSourceTrainingLoss,
    shape_labels,
)
from models.diffusion.dp_prototype import DPPrototypePlanner
from tests import test_hdp


class _PairedShapeDDPToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prototype_mode = "paired_shape"
        self.shape_format = SHAPE_FORMAT
        self.future_len = 3
        centers = torch.tensor([
            [[0.25, 0.0], [0.5, 0.0], [0.75, 0.0]],
            [[0.0, 0.25], [0.0, 0.5], [0.0, 0.75]],
        ])
        self.register_buffer("noise_templates", centers)
        distances = (centers[:, None] - centers[None]).square().mean((-1, -2))
        off_diagonal = ~torch.eye(2, dtype=torch.bool)
        self.register_buffer("prototype_distances", distances / distances[off_diagonal].mean())
        self.router = torch.nn.Linear(1, 2)
        self.domain_adapters = torch.nn.ModuleDict({
            "car": torch.nn.Linear(1, 2), "dog": torch.nn.Linear(1, 2),
        })
        self.decoder = SimpleNamespace(decoder=SimpleNamespace(
            _state_normalizer=SimpleNamespace(std=torch.ones(1, 4))))

    def router_logits(self, inputs, *, use_goal):
        return self.router(inputs["feature"])

    def template_predictions(self, inputs, ids, neighbor_noise, with_grad=False, *, domain=None):
        batch = len(ids)
        offset = self.domain_adapters[domain](inputs["feature"])
        xy = self.noise_templates[ids] + offset[:, None, :]
        heading = torch.zeros(batch, self.future_len, 2, device=xy.device)
        ego = torch.cat((xy, heading), dim=-1)
        return torch.cat((ego[:, None], neighbor_noise), dim=1)


def _paired_shape_ddp_worker(rank, init_file, output_dir, initial_state):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        model = _PairedShapeDDPToy()
        model.load_state_dict(initial_state, strict=True)
        wrapped = DistributedDataParallel(PairedShapeTrainingLoss(model), find_unused_parameters=False)
        wrapped.zero_grad(set_to_none=True)
        anchors = model.noise_templates.detach().clone()
        for batch_index in range(2):
            active = batch_index == 0 or rank == 0
            # The second global batch has one effective pair on rank 0; rank 1
            # still participates in DDP backward with a zero contribution.
            record = rank if batch_index == 0 else 2
            car, dog, noises = _toy_pair(record)
            context = wrapped.no_sync() if batch_index == 0 else torch.enable_grad()
            with context:
                loss, _ = wrapped(car, dog, noises)
                scaled = loss * (2.0 / 3.0 if active else 0.0)
                scaled.backward()
        if rank == 0:
            torch.save({
                "grad": {name: p.grad.detach().cpu().clone() if p.grad is not None else None
                         for name, p in model.named_parameters()},
                "centers": model.noise_templates.detach().cpu().clone(),
                "initial_centers": anchors.cpu(),
            }, Path(output_dir) / "paired_shape_ddp.pt")
    finally:
        dist.destroy_process_group()


def _toy_pair(record):
    feature = torch.tensor([[0.2 + 0.3 * record]])
    inputs = {"feature": feature}
    mask = torch.ones(1, 3, dtype=torch.bool)
    car_target = torch.zeros(1, 3, 4)
    dog_target = torch.zeros(1, 3, 4)
    if record % 2 == 0:
        car_target[0, :, 0] = torch.tensor([0.25, 0.5, 0.75])
        dog_target[0, :, 1] = torch.tensor([0.25, 0.5, 0.75])
    else:
        car_target[0, :, 1] = torch.tensor([0.25, 0.5, 0.75])
        dog_target[0, :, 0] = torch.tensor([0.25, 0.5, 0.75])
    return ((inputs, car_target, mask), (inputs, dog_target, mask),
            (torch.zeros(1, 0, 3, 4), torch.zeros(1, 0, 3, 4)))


class PairedShapePrototypeTests(unittest.TestCase):
    def _model(self):
        config = test_hdp.HDPTests()._config("dp")
        config.planner = "dp_prototype"
        config.prototype_count = 3
        config.prototype_mode = "paired_shape"
        config.dp_sampling_mode = "direct"
        # Includes a closed shape and a zero shape; centers are distinct.
        config.prototype_shape_centers = [
            [[0.2, 0.0], [0.4, 0.0], [0.2, 0.0]] + [[0.0, 0.0]] * 9,
            [[0.0, 0.0]] * 12,
            [[0.0, 0.2], [0.0, 0.4], [0.0, 0.2]] + [[0.0, 0.0]] * 9,
        ]
        return DPPrototypePlanner(config).eval()

    def _inputs(self):
        return {key: value[:1] for key, value in test_hdp.HDPTests()._inputs().items()}

    def _noise(self, model):
        return torch.zeros(1, model.predicted_neighbor_num, model.future_len, 4)

    def test_domain_scale_and_progress_change_output_without_changing_path_identity(self):
        model = self._model()
        inputs, noise = self._inputs(), self._noise(self._model())
        sampled = torch.zeros(1, 1 + model.predicted_neighbor_num, 12, 4)
        sampled[:, 0, :, 0] = 1
        sampled[:, 0, :, 2] = 0.25
        sampled[:, 1:] = 7
        model.sample = lambda inputs, initial_noise, with_grad=False: sampled
        for head in model.domain_adapters.values():
            with torch.no_grad():
                head.weight.zero_()
                head.bias.zero_()
        with torch.no_grad():
            model.domain_adapters["car"].bias[0] = math.log(2)
            model.domain_adapters["car"].bias[1:] = torch.arange(12, dtype=torch.float32)
            model.domain_adapters["dog"].bias[0] = 0
            model.domain_adapters["dog"].bias[1:] = -torch.arange(12, dtype=torch.float32)
        seen = []
        original_sample = model.sample

        def record_sample(inputs, initial_noise, with_grad=False):
            seen.append(initial_noise.detach().clone())
            return original_sample(inputs, initial_noise, with_grad)

        model.sample = record_sample
        car = model.template_predictions(inputs, torch.tensor([0]), noise, domain="car")
        dog = model.template_predictions(inputs, torch.tensor([0]), noise, domain="dog")
        self.assertFalse(torch.allclose(car[:, 0, :, :2], dog[:, 0, :, :2]))
        torch.testing.assert_close(seen[0], seen[1])
        torch.testing.assert_close(car[:, 1:], sampled[:, 1:])
        torch.testing.assert_close(dog[:, 1:], sampled[:, 1:])
        self.assertEqual(model.prototype_domain, "dog")

    def test_one_dit_call_and_domain_head_gradient_routing(self):
        model = self._model()
        calls = []
        handle = model.decoder.decoder.dit.register_forward_hook(lambda *args: calls.append(1))
        try:
            prediction = model.template_predictions(
                self._inputs(), torch.tensor([0]), self._noise(model), with_grad=True, domain="car"
            )
        finally:
            handle.remove()
        self.assertEqual(len(calls), 1)
        prediction.square().mean().backward()
        self.assertIsNone(model.domain_adapters["dog"].weight.grad)
        self.assertIsNotNone(model.domain_adapters["car"].weight.grad)
        self.assertIsNone(model.router.weight.grad)
        dit_parameter = model.decoder.decoder.dit.final_layer.proj[-1].weight
        self.assertIsNotNone(dit_parameter.grad)
        self.assertTrue(torch.isfinite(dit_parameter.grad).all())
        self.assertIsNone(model.noise_templates.grad)

    def test_labels_are_prediction_independent_and_masked_frames_do_not_count(self):
        model = self._model()
        target = torch.zeros(1, 12, 4)
        mask = torch.ones(1, 12, dtype=torch.bool)
        first = shape_labels(model, target, mask)
        self.assertEqual(first.item(), 1)
        with torch.no_grad():
            model.router.weight.normal_()
            for head in model.domain_adapters.values():
                head.weight.normal_()
        torch.testing.assert_close(shape_labels(model, target, mask), first)
        target[0, :, 0] = torch.linspace(0, 1, 12)
        changed = target.clone()
        changed[:, 8:, :2] = 1000
        partial = mask.clone()
        partial[:, 8:] = False
        masked_baseline = shape_labels(model, target, partial)
        torch.testing.assert_close(shape_labels(model, changed, partial), masked_baseline)

    def test_goal_changes_both_paired_routers_and_dog_inference_but_not_source(self):
        config = test_hdp.HDPTests()._config("dp_prototype")
        config.prototype_mode, config.dp_sampling_mode = "paired_shape", "direct"
        config.prototype_count, config.prototype_shape_format = 3, P8_FORMAT
        config.prototype_goal_weight = 1. / 64
        config.prototype_shape_centers = [
            [[i / 12., 0.] for i in range(1, 13)], [[0., 0.]] * 12,
            [[0., i / 12.] for i in range(1, 13)]]
        model = DPPrototypePlanner(config).eval()
        with torch.no_grad():
            model.router.weight.zero_()
            model.router.bias.zero_()
        inputs = self._inputs()
        route = inputs["route_lanes"].zero_()
        route[0, 0, 0, 2] = 3.
        route[0, 1, 0, :4] = torch.tensor([3., 0., 0., 6.])
        car = config.observation_normalizer(inputs)
        route.zero_()
        route[0, 0, 0, 3] = 6.
        dog = config.observation_normalizer(inputs)
        target = torch.zeros(1, 12, 4)
        target[0, :, 0] = torch.arange(1, 13) / 6.
        mask, noise = torch.ones(1, 12, dtype=torch.bool), self._noise(model)
        self.assertEqual(shape_labels(model, target, mask).item(), 1)
        _, source = ShapeSourceTrainingLoss(model)((car, target, mask), noise)
        self.assertAlmostEqual(source["router_loss"].item(), math.log(3), places=6)
        _, pair = PairedShapeTrainingLoss(model)((car, target, mask), (dog, target, mask), (noise, noise))
        expected = torch.tensor([-100., -36., -4.]).div(64).softmax(-1)
        torch.testing.assert_close(pair["car_probabilities"], torch.tensor([-50., -34., -18.]).div(64).softmax(-1))
        torch.testing.assert_close(pair["dog_probabilities"], expected)
        _, result = model(dog)
        torch.testing.assert_close(result["weights"][0], expected)
        self.assertEqual(result["prototype_ids"].item(), 2)

    def test_pair_alignment_uses_off_diagonal_cost_even_for_uniform_probabilities(self):
        model = self._model()
        distances = model.prototype_distances
        uniform = torch.full((1, 3), 1 / 3)
        alignment = (uniform[:, :, None] * uniform[:, None, :] * distances).sum()
        self.assertGreater(alignment.item(), 0)
        same = distances[0, 0]
        far = distances[0, 2]
        self.assertLess(same.item(), far.item())
        self.assertEqual(same.item(), 0)

    def test_source_and_paired_losses_are_finite_and_keep_centers_fixed(self):
        model = self._model()
        anchor = model.noise_templates.detach().clone()
        inputs = self._inputs()
        target = torch.zeros(1, 12, 4)
        target[0, :, 0] = torch.linspace(0, 0.2, 12)
        mask = torch.ones(1, 12, dtype=torch.bool)
        batch = (inputs, target, mask)
        noise = self._noise(model)
        source_loss, _ = ShapeSourceTrainingLoss(model)(batch, noise)
        self.assertTrue(torch.isfinite(source_loss))
        source_loss.backward()
        self.assertIsNotNone(model.router.weight.grad)
        self.assertIsNotNone(model.domain_adapters["car"].weight.grad)
        self.assertIsNone(model.domain_adapters["dog"].weight.grad)

        model.zero_grad(set_to_none=True)
        other_target = target.clone()
        other_target[0, :, 1] = torch.linspace(0, 0.2, 12)
        paired_loss, metrics = PairedShapeTrainingLoss(model)(
            batch, (inputs, other_target, mask), (noise, noise)
        )
        self.assertTrue(torch.isfinite(paired_loss))
        self.assertTrue(torch.isfinite(metrics["pair_alignment"]))
        paired_loss.backward()
        for domain in ("car", "dog"):
            self.assertIsNotNone(model.domain_adapters[domain].weight.grad)
            self.assertTrue(torch.isfinite(model.domain_adapters[domain].weight.grad).all())
        self.assertIsNotNone(model.router.weight.grad)
        self.assertIsNone(model.noise_templates.grad)
        torch.testing.assert_close(model.noise_templates.detach(), anchor)

    def test_strict_checkpoint_roundtrip_preserves_centers_and_both_heads(self):
        model = self._model()
        args = {"planner": "dp_prototype", "diffusion_model_type": "x_start", "future_len": 12,
                "prototype_count": 3, "prototype_mode": "paired_shape", "dp_sampling_mode": "direct",
                "prototype_shape_centers": model.noise_templates[..., :2].tolist()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"model": model.state_dict(), "model_args": args}, path)
            restored = self._model()
            load_pretrained(restored, path, "model", args)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)

    def test_invalid_centers_and_unknown_domain_fail_clearly(self):
        config = test_hdp.HDPTests()._config("dp")
        config.planner, config.prototype_count = "dp_prototype", 3
        config.prototype_mode, config.dp_sampling_mode = "paired_shape", "direct"
        config.prototype_shape_centers = [[[0, 0]] * 12] * 3
        with self.assertRaisesRegex(ValueError, "distinct"):
            DPPrototypePlanner(config)
        model = self._model()
        with self.assertRaisesRegex(ValueError, "Unknown prototype domain"):
            model.template_predictions(self._inputs(), torch.tensor([0]), self._noise(model), domain="truck")

    def test_two_rank_gloo_gradients_match_global_mean_with_rank0_tail(self):
        import torch.multiprocessing as mp

        torch.set_num_threads(1)
        torch.manual_seed(37)
        reference = _PairedShapeDDPToy()
        initial_state = {key: value.detach().cpu().clone() for key, value in reference.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            init_file = str(Path(directory) / "gloo_init")
            context = mp.get_context("spawn")
            workers = [context.Process(target=_paired_shape_ddp_worker,
                                       args=(rank, init_file, directory, initial_state))
                       for rank in range(2)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(75)
                self.assertFalse(worker.is_alive(), "paired shape Gloo worker timed out")
                self.assertEqual(worker.exitcode, 0)
            actual = torch.load(Path(directory) / "paired_shape_ddp.pt", map_location="cpu",
                                weights_only=True)

        reference.load_state_dict(initial_state, strict=True)
        loss_fn = PairedShapeTrainingLoss(reference)
        for record in range(3):
            car, dog, noises = _toy_pair(record)
            loss, _ = loss_fn(car, dog, noises)
            (loss / 3).backward()
        for name, parameter in reference.named_parameters():
            observed = actual["grad"][name]
            self.assertIsNotNone(observed, name)
            torch.testing.assert_close(observed, parameter.grad, rtol=1e-5, atol=1e-7,
                                       msg=f"Gradient mismatch for {name}")
        for name in ("router.weight", "domain_adapters.car.weight", "domain_adapters.dog.weight"):
            self.assertGreater(actual["grad"][name].abs().sum().item(), 0, name)
        torch.testing.assert_close(actual["centers"], actual["initial_centers"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
