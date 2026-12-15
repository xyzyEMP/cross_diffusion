import json
import random
import tempfile
import types
import unittest
from pathlib import Path
from datetime import timedelta

import torch
import torch.nn.functional as F

from engine.dp_prototype_training import (
    PairedTrainingLoss, backward_templates, combine_pair_errors, paired_router_loss, pair_errors,
)
from scripts.train_dp_prototype import OpenLoopSelection, replay_training_rng


class ToyDPPrototype(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.noise_templates = torch.nn.Parameter(torch.tensor([
            [[0.2, -0.3, 0.4, 0.1], [0.5, 0.2, -0.1, 0.3], [-0.2, 0.6, 0.1, -0.4]],
            [[-0.4, 0.1, 0.3, 0.2], [0.1, -0.5, 0.2, 0.4], [0.3, 0.2, -0.6, 0.1]],
            [[0.6, 0.2, -0.3, 0.1], [-0.2, 0.4, 0.5, -0.1], [0.1, -0.3, 0.2, 0.5]],
        ]))
        self.fixed_weight = torch.tensor([
            [1.0, 0.2, 0.0, -0.1], [0.1, 0.8, 0.3, 0.0],
            [-0.2, 0.1, 1.1, 0.2], [0.0, -0.1, 0.2, 0.9],
        ])
        self.fixed_bias = torch.tensor([0.1, -0.2, 0.05, 0.15])
        self.scene_projection = torch.nn.Linear(4, 4)
        with torch.no_grad():
            self.scene_projection.weight.copy_(torch.tensor([
                [0.8, 0.1, 0.0, -0.1], [0.0, 0.9, 0.2, 0.0],
                [-0.1, 0.0, 0.7, 0.1], [0.2, -0.1, 0.0, 0.8],
            ]))
            self.scene_projection.bias.copy_(torch.tensor([0.05, -0.1, 0.0, 0.1]))
        self.prediction_scale = torch.nn.Parameter(torch.tensor(0.9))
        self.decoder = types.SimpleNamespace(decoder=types.SimpleNamespace(
            _state_normalizer=types.SimpleNamespace(std=torch.tensor([[0.5, 1.0, 2.0, 0.25]]))))
        self.router = torch.nn.Linear(4, 3)
        with torch.no_grad():
            self.router.weight.copy_(torch.tensor([
                [0.2, -0.3, 0.1, 0.4], [-0.1, 0.5, 0.3, -0.2], [0.4, 0.1, -0.4, 0.2],
            ]))
            self.router.bias.copy_(torch.tensor([0.1, -0.2, 0.05]))

    def template_predictions(self, inputs, ids, neighbor_noise, with_grad=False):
        scene = inputs["scene"]
        prediction = F.linear(
            self.noise_templates[ids] + self.prediction_scale * scene[:, None, :] + neighbor_noise[:, 0],
            self.fixed_weight, self.fixed_bias,
        )
        return prediction[:, None]

    def scene_features(self, inputs):
        return self.scene_projection(inputs["scene"])


class DPPrototypeTrainingTests(unittest.TestCase):
    def test_open_loop_selection_uses_mean_ade_fde_score(self):
        selector = OpenLoopSelection(min_epochs=1, patience=8)
        validation_metrics = [
            {"epoch": 1, "ade": 1., "fde": 8.},
            {"epoch": 2, "ade": 8., "fde": 1.},
            {"epoch": 3, "ade": 4., "fde": 4.},
        ]
        updates = [selector.update(row["epoch"], (row["ade"] + row["fde"]) / 2)
                   for row in validation_metrics]

        self.assertEqual(updates[-1], (True, False))
        self.assertEqual(selector.best, {"epoch": 3, "score": 4.})

    def test_open_loop_selection_tie_keeps_earliest_epoch(self):
        selector = OpenLoopSelection(min_epochs=1, patience=2)
        self.assertEqual(selector.update(1, 0.5), (True, False))
        self.assertEqual(selector.update(2, 0.5), (False, False))
        self.assertEqual(selector.best, {"epoch": 1, "score": 0.5})

    def test_open_loop_selection_min_epochs_patience_and_improvement_reset(self):
        selector = OpenLoopSelection(min_epochs=3, patience=2)
        self.assertEqual(selector.update(1, 1.), (True, False))
        self.assertEqual(selector.update(2, 1.1), (False, False))
        self.assertEqual(selector.stale, 0)
        self.assertEqual(selector.update(3, 1.2), (False, False))
        self.assertEqual(selector.stale, 1)
        self.assertEqual(selector.update(4, 0.9), (True, False))
        self.assertEqual(selector.stale, 0)
        self.assertEqual(selector.update(5, 1.), (False, False))
        self.assertEqual(selector.update(6, 1.1), (False, True))
        self.assertEqual(selector.best, {"epoch": 4, "score": 0.9})

    def test_open_loop_selection_rejects_nonfinite_or_negative_score(self):
        for score in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.subTest(score=score), self.assertRaises(ValueError):
                OpenLoopSelection().update(1, score)

    def test_resume_replays_shuffle_and_noise_streams_and_rejects_changed_order(self):
        dataset = types.SimpleNamespace(
            support_ids=[11, 22],
            pairs_by_target={
                11: [{"record_id": "a"}, {"record_id": "b"}],
                22: [{"record_id": "c"}, {"record_id": "d"}],
            },
        )
        config = types.SimpleNamespace(predicted_neighbor_num=1, future_len=2)
        temporary_source = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_source.cleanup)
        source = Path(temporary_source.name)
        original_order_rng = random.Random(37)
        original_noise_rng = torch.Generator(device="cpu").manual_seed(41)

        def run_epoch(order_rng, noise_rng):
            dogs = list(dataset.support_ids)
            order_rng.shuffle(dogs)
            records, noises = [], []
            for dog_id in dogs:
                pairs = list(dataset.pairs_by_target[dog_id])
                order_rng.shuffle(pairs)
                for pair in pairs:
                    records.append(pair["record_id"])
                    noises.extend(torch.randn(
                        (1, config.predicted_neighbor_num, config.future_len, 4),
                        generator=noise_rng) for _ in range(2))
            return records, noises

        for epoch in range(1, 4):
            records, _ = run_epoch(original_order_rng, original_noise_rng)
            (source / f"pairs_epoch_{epoch}.json").write_text(json.dumps(
                [{"record_id": record} for record in records]))
        expected_records, expected_noises = run_epoch(original_order_rng, original_noise_rng)

        resumed_order_rng = random.Random(37)
        resumed_noise_rng = torch.Generator(device="cpu").manual_seed(41)
        replay_training_rng(dataset, config, resumed_order_rng, resumed_noise_rng, 3, source)
        actual_records, actual_noises = run_epoch(resumed_order_rng, resumed_noise_rng)
        self.assertEqual(actual_records, expected_records)
        for actual, expected in zip(actual_noises, expected_noises):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        rows_path = source / "pairs_epoch_2.json"
        rows = json.loads(rows_path.read_text())
        rows[0], rows[1] = rows[1], rows[0]
        rows_path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "Resume pair order differs from saved epoch 2"):
            replay_training_rng(dataset, config, random.Random(37),
                                torch.Generator(device="cpu").manual_seed(41), 3, source)

    @staticmethod
    def _batch(scene, target, valid_horizon):
        mask = torch.zeros(1, target.shape[0], dtype=torch.bool)
        mask[:, :valid_horizon] = True
        return ({"scene": torch.tensor([scene], dtype=torch.float32)},
                target.unsqueeze(0), mask)

    @staticmethod
    def _noise(seed):
        return torch.randn(1, 1, 3, 4, generator=torch.Generator().manual_seed(seed))

    @staticmethod
    def _direct_errors(model, batch, noise):
        inputs, target, mask = batch
        prediction = F.linear(
            model.noise_templates + model.prediction_scale * inputs["scene"][:, None, :] + noise[:, 0],
            model.fixed_weight, model.fixed_bias,
        )
        std = model.decoder.decoder._state_normalizer.std.reshape(-1, 4)[0]
        return (((prediction - target) / std).square().sum(-1) * mask).sum(-1) / mask.sum()

    def test_pair_error_reductions_select_expected_template_and_split_ties(self):
        car_error = torch.tensor([1.0, 6.0, 9.0], requires_grad=True)
        dog_error = torch.tensor([9.0, 6.0, 1.0], requires_grad=True)

        mean_pair_error = combine_pair_errors(car_error, dog_error)
        max_pair_error = combine_pair_errors(car_error, dog_error, reduction="max")
        self.assertEqual(mean_pair_error.argmin().item(), 0)
        self.assertEqual(max_pair_error.argmin().item(), 1)

        max_pair_error.sum().backward()
        torch.testing.assert_close(car_error.grad, torch.tensor([0.0, 0.5, 1.0]))
        torch.testing.assert_close(dog_error.grad, torch.tensor([1.0, 0.5, 0.0]))

    def test_max_chunked_backward_matches_direct_trajectory_gradients(self):
        pairs = [
            (self._batch([0.2, -0.1, 0.3, 0.0], torch.tensor([
                [0.1, 0.2, -0.3, 0.4], [0.4, -0.2, 0.1, 0.0], [-0.1, 0.5, 0.2, -0.2],
            ]), 2), self._batch([-0.3, 0.4, 0.1, -0.2], torch.tensor([
                [0.5, 0.1, 0.2, -0.3], [0.1, -0.4, 0.3, 0.2], [-0.2, 0.2, -0.1, 0.4],
            ]), 1), self._noise(13), self._noise(17)),
            (self._batch([-0.2, 0.3, 0.0, 0.5], torch.tensor([
                [-0.3, 0.2, 0.1, 0.4], [0.2, -0.1, 0.3, -0.5], [0.4, 0.1, -0.2, 0.2],
            ]), 1), self._batch([0.4, 0.0, -0.3, 0.2], torch.tensor([
                [0.2, -0.5, 0.3, 0.1], [-0.4, 0.2, 0.0, 0.5], [0.1, 0.3, -0.2, -0.1],
            ]), 3), self._noise(19), self._noise(23)),
        ]
        temperature = 0.7
        model = ToyDPPrototype()
        posteriors = []
        direct_loss = 0.
        for car, dog, car_noise, dog_noise in pairs:
            car_error = self._direct_errors(model, car, car_noise)
            dog_error = self._direct_errors(model, dog, dog_noise)
            pair_error = torch.maximum(car_error, dog_error)
            posterior = (-pair_error.detach() / temperature).softmax(0)
            posteriors.append(posterior)
            direct_loss = direct_loss + (posterior * pair_error).sum() / len(pairs)
        direct_loss.backward()
        expected_templates = model.noise_templates.grad.detach().clone()
        expected_scale = model.prediction_scale.grad.detach().clone()

        for chunk_size in (1, 2):
            model.noise_templates.grad = None
            model.prediction_scale.grad = None
            posterior_input = posteriors[0].detach().requires_grad_()
            backward_templates(model, *pairs[0][:2], pairs[0][2:], posterior_input.detach(),
                               chunk_size=chunk_size, pair_count=len(pairs),
                               pair_error_reduction="max")
            backward_templates(model, *pairs[1][:2], pairs[1][2:], posteriors[1],
                               chunk_size=chunk_size, pair_count=len(pairs),
                               pair_error_reduction="max")
            torch.testing.assert_close(model.noise_templates.grad, expected_templates,
                                       atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(model.prediction_scale.grad, expected_scale,
                                       atol=1e-6, rtol=1e-5)
            self.assertIsNone(posterior_input.grad)

    def test_shared_pair_posterior_and_chunked_backward_match_direct_gradient(self):
        model = ToyDPPrototype()
        pairs = [
            (self._batch([0.2, -0.1, 0.3, 0.0], torch.tensor([
                [0.1, 0.2, -0.3, 0.4], [0.4, -0.2, 0.1, 0.0], [-0.1, 0.5, 0.2, -0.2],
            ]), 2), self._batch([-0.3, 0.4, 0.1, -0.2], torch.tensor([
                [0.5, 0.1, 0.2, -0.3], [0.1, -0.4, 0.3, 0.2], [-0.2, 0.2, -0.1, 0.4],
            ]), 1), self._noise(13), self._noise(17)),
            (self._batch([-0.2, 0.3, 0.0, 0.5], torch.tensor([
                [-0.3, 0.2, 0.1, 0.4], [0.2, -0.1, 0.3, -0.5], [0.4, 0.1, -0.2, 0.2],
            ]), 1), self._batch([0.4, 0.0, -0.3, 0.2], torch.tensor([
                [0.2, -0.5, 0.3, 0.1], [-0.4, 0.2, 0.0, 0.5], [0.1, 0.3, -0.2, -0.1],
            ]), 3), self._noise(19), self._noise(23)),
        ]
        temperature = 0.7
        reference_loss = 0.
        posteriors = []
        for car, dog, car_noise, dog_noise in pairs:
            car_error = self._direct_errors(model, car, car_noise)
            dog_error = self._direct_errors(model, dog, dog_noise)
            posterior = (-(car_error + dog_error) / (2 * temperature)).softmax(0).detach()
            posteriors.append(posterior)
            reference_loss = reference_loss + (posterior * (car_error + dog_error) / 2).sum() / len(pairs)
            chunked_car, chunked_dog = pair_errors(model, car, dog, (car_noise, dog_noise), chunk_size=1)
            torch.testing.assert_close(chunked_car, car_error.detach())
            torch.testing.assert_close(chunked_dog, dog_error.detach())
        reference_loss.backward()
        expected_gradient = model.noise_templates.grad.detach().clone()

        model.noise_templates.grad = None
        for (car, dog, car_noise, dog_noise), posterior in zip(pairs, posteriors):
            backward_templates(model, car, dog, (car_noise, dog_noise), posterior,
                               chunk_size=1, pair_count=len(pairs))
        torch.testing.assert_close(model.noise_templates.grad, expected_gradient, atol=1e-6, rtol=1e-5)

    def test_car_and_dog_horizons_are_normalized_independently(self):
        model = ToyDPPrototype()
        car = self._batch([0.1, 0.2, -0.1, 0.0], torch.ones(3, 4), 1)
        dog = self._batch([-0.2, 0.0, 0.3, 0.1], torch.ones(3, 4), 3)
        car_noise, dog_noise = self._noise(29), self._noise(31)
        car_errors, dog_errors = pair_errors(model, car, dog, (car_noise, dog_noise), chunk_size=2)
        torch.testing.assert_close(car_errors, self._direct_errors(model, car, car_noise))
        torch.testing.assert_close(dog_errors, self._direct_errors(model, dog, dog_noise))
        self.assertFalse(torch.allclose(car_errors, dog_errors))

    def test_router_cross_entropy_uses_same_posterior_for_both_scenes(self):
        model = ToyDPPrototype()
        car = self._batch([0.2, -0.1, 0.4, 0.3], torch.zeros(3, 4), 1)
        dog = self._batch([-0.3, 0.5, 0.1, -0.2], torch.zeros(3, 4), 3)
        posterior = torch.tensor([0.15, 0.25, 0.60])

        car_log_probs = model.router(model.scene_features(car[0])).log_softmax(-1).squeeze(0)
        dog_log_probs = model.router(model.scene_features(dog[0])).log_softmax(-1).squeeze(0)
        direct_loss = -(posterior * (car_log_probs + dog_log_probs) / 2).sum()
        direct_loss.backward()
        expected_weight_grad = model.router.weight.grad.detach().clone()
        expected_bias_grad = model.router.bias.grad.detach().clone()

        model.router.zero_grad(set_to_none=True)
        actual_loss, agreement = paired_router_loss(model, car, dog, posterior)
        actual_loss.backward()
        torch.testing.assert_close(model.router.weight.grad, expected_weight_grad)
        torch.testing.assert_close(model.router.bias.grad, expected_bias_grad)
        self.assertEqual(agreement, (car_log_probs.argmax() == dog_log_probs.argmax()).item())

    def test_router_features_only_train_when_requested_and_match_direct_gradients(self):
        car = self._batch([0.2, -0.1, 0.4, 0.3], torch.zeros(3, 4), 1)
        dog = self._batch([-0.3, 0.5, 0.1, -0.2], torch.zeros(3, 4), 3)
        posterior = torch.tensor([0.15, 0.25, 0.60], requires_grad=True)
        model = ToyDPPrototype()

        loss, _ = paired_router_loss(model, car, dog, posterior.detach())
        loss.backward()
        self.assertIsNone(model.scene_projection.weight.grad)
        self.assertIsNotNone(model.router.weight.grad)
        self.assertIsNone(posterior.grad)

        model.zero_grad(set_to_none=True)
        posterior.grad = None
        features = model.scene_features(car[0]), model.scene_features(dog[0])
        direct_loss = -(posterior.detach() * (
            model.router(features[0]).log_softmax(-1).squeeze(0)
            + model.router(features[1]).log_softmax(-1).squeeze(0)
        ) / 2).sum()
        direct_loss.backward()
        expected_projection_grad = model.scene_projection.weight.grad.detach().clone()
        expected_router_grad = model.router.weight.grad.detach().clone()

        model.zero_grad(set_to_none=True)
        loss, _ = paired_router_loss(model, car, dog, posterior.detach(), train_features=True)
        loss.backward()
        torch.testing.assert_close(model.scene_projection.weight.grad, expected_projection_grad)
        torch.testing.assert_close(model.router.weight.grad, expected_router_grad)
        self.assertIsNone(model.noise_templates.grad)
        self.assertIsNone(posterior.grad)

    def test_chunked_backward_matches_direct_backbone_gradient(self):
        model = ToyDPPrototype()
        car = self._batch([0.2, -0.1, 0.3, 0.0], torch.tensor([
            [0.1, 0.2, -0.3, 0.4], [0.4, -0.2, 0.1, 0.0], [-0.1, 0.5, 0.2, -0.2],
        ]), 2)
        dog = self._batch([-0.3, 0.4, 0.1, -0.2], torch.tensor([
            [0.5, 0.1, 0.2, -0.3], [0.1, -0.4, 0.3, 0.2], [-0.2, 0.2, -0.1, 0.4],
        ]), 1)
        noises = self._noise(41), self._noise(43)
        posterior = torch.tensor([0.2, 0.3, 0.5])
        direct_loss = (posterior * (self._direct_errors(model, car, noises[0])
                                    + self._direct_errors(model, dog, noises[1])) / 2).sum()
        direct_loss.backward()
        expected_grad = model.prediction_scale.grad.detach().clone()

        model.prediction_scale.grad = None
        backward_templates(model, car, dog, noises, posterior, chunk_size=1, pair_count=1)
        torch.testing.assert_close(model.prediction_scale.grad, expected_grad, atol=1e-6, rtol=1e-5)

    def test_ddp_unequal_microbatches_and_zero_weight_rank_match_dog_average(self):
        with tempfile.TemporaryDirectory() as temporary:
            init_file = Path(temporary) / "gloo_init"
            torch.multiprocessing.spawn(
                _ddp_router_worker, args=(str(init_file), temporary), nprocs=2, join=True,
            )
            actual = torch.load(Path(temporary) / "gradients.pt", weights_only=True)

        reference = ToyDPPrototype()
        pairs = _ddp_test_pairs(self)
        for group, dog_groups in (("group1", (pairs[:2], pairs[2:3])),
                                  ("group2", (pairs[:2],))):
            reference.zero_grad(set_to_none=True)
            dog_losses = []
            for dog_pairs in dog_groups:
                losses = [paired_router_loss(reference, car, dog, posterior)[0]
                          for car, dog, posterior in dog_pairs]
                dog_losses.append(sum(losses) / len(losses))
            (sum(dog_losses) / len(dog_losses)).backward()
            torch.testing.assert_close(actual[group], reference.router.weight.grad,
                                       rtol=1e-6, atol=1e-7)

        reference.zero_grad(set_to_none=True)
        car, dog, _ = pairs[0]
        noises = self._noise(101), self._noise(103)
        posterior = torch.tensor([0.2, 0.3, 0.5])
        loss = sum(PairedTrainingLoss(reference, "templates")(
            car, dog, noises, posterior, ids=torch.arange(start, min(start + 2, 3))
        )[0] for start in (0, 2))
        loss.backward()
        torch.testing.assert_close(actual["templates"], reference.noise_templates.grad,
                                   rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(actual["template_scale"], reference.prediction_scale.grad,
                                   rtol=1e-6, atol=1e-7)


def _ddp_test_pairs(test):
    return [
        (test._batch([0.2, -0.1, 0.4, 0.3], torch.zeros(3, 4), 1),
         test._batch([-0.3, 0.5, 0.1, -0.2], torch.zeros(3, 4), 3),
         torch.tensor([0.15, 0.25, 0.60])),
        (test._batch([-0.2, 0.3, 0.0, 0.5], torch.zeros(3, 4), 2),
         test._batch([0.4, 0.0, -0.3, 0.2], torch.zeros(3, 4), 1),
         torch.tensor([0.50, 0.20, 0.30])),
        (test._batch([0.3, 0.2, -0.1, 0.4], torch.zeros(3, 4), 3),
         test._batch([-0.1, -0.2, 0.5, 0.1], torch.zeros(3, 4), 2),
         torch.tensor([0.25, 0.35, 0.40])),
    ]


def _ddp_router_worker(rank, init_file, output_dir):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        test = DPPrototypeTrainingTests()
        model = ToyDPPrototype()
        wrapped = DistributedDataParallel(PairedTrainingLoss(model, "router"),
                                          find_unused_parameters=True, broadcast_buffers=False)
        all_pairs = _ddp_test_pairs(test)
        for group in (1, 2):
            model.zero_grad(set_to_none=True)
            pairs = (all_pairs[:2] if rank == 0 else all_pairs[2:]) if group == 1 else (
                all_pairs[:2] if rank == 0 else [all_pairs[0]])
            active_dogs = 2 if group == 1 else 1
            scale = 2.0 / active_dogs / len(pairs) if rank == 0 or group == 1 else 0.0
            for index, (car, dog, posterior) in enumerate(pairs):
                context = wrapped.no_sync() if index < len(pairs) - 1 else torch.enable_grad()
                with context:
                    loss, _ = wrapped(car, dog, (None, None), posterior)
                    (loss * scale).backward()
            if rank == 0:
                gradients = torch.load(Path(output_dir) / "gradients.pt", weights_only=True) \
                    if (Path(output_dir) / "gradients.pt").exists() else {}
                gradients[f"group{group}"] = model.router.weight.grad.cpu()
                torch.save(gradients, Path(output_dir) / "gradients.pt")

        model = ToyDPPrototype()
        wrapped = DistributedDataParallel(PairedTrainingLoss(model, "templates"),
                                          find_unused_parameters=True, broadcast_buffers=False)
        car, dog, _ = all_pairs[0]
        noises = test._noise(101), test._noise(103)
        posterior = torch.tensor([0.2, 0.3, 0.5])
        for index, start in enumerate((0, 2)):
            ids = torch.arange(start, min(start + 2, 3))
            with wrapped.no_sync() if index == 0 else torch.enable_grad():
                loss, _ = wrapped(car, dog, noises, posterior, ids)
                (loss * (2.0 if rank == 0 else 0.0)).backward()
        if rank == 0:
            gradients = torch.load(Path(output_dir) / "gradients.pt", weights_only=True)
            gradients["templates"] = model.noise_templates.grad.cpu()
            gradients["template_scale"] = model.prediction_scale.grad.cpu()
            torch.save(gradients, Path(output_dir) / "gradients.pt")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
