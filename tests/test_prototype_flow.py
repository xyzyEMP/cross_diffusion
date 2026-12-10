import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from engine.prototype_inversion import invert_pair, joint_prototype_loss
from models.diffusion.prototype_flow import PrototypeFlowPlanner
from utils.config import Config


class PrototypeFlowTests(unittest.TestCase):
    def test_router_learns_from_disjoint_support_and_query_batches(self):
        from models.diffusion.prototype_router import PrototypeRouter

        torch.manual_seed(43)
        router = PrototypeRouter(8, 4, 3)
        support, query = torch.randn(5, 8), torch.randn(3, 8)
        labels = torch.eye(4)
        loss = router.episodic_loss(support, labels[[0, 1, 2, 3, 0]], query, labels[[1, 2, 0]])
        loss.backward()
        for parameter in (router.prior.weight, router.log_metric):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()), 0.)

    @staticmethod
    def _config():
        raw = json.loads(Path("checkpoints/args.json").read_text())
        raw.update(hidden_dim=12, num_heads=3, encoder_depth=1, decoder_depth=1,
                   future_len=12, device="cpu", planner="prototype_flow",
                   diffusion_model_type="velocity", prototype_count=4, prototype_dim=3, flow_steps=3)
        raw["state_normalizer"] = {"mean": [0, 0, 0, 0], "std": [0.5, 0.5, 1, 1]}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "args.json"
            path.write_text(json.dumps(raw))
            return Config(str(path), guidance_fn=None)

    @staticmethod
    def _inputs(batch=1):
        return {
            "ego_current_state": torch.zeros(batch, 10),
            "neighbor_agents_past": torch.zeros(batch, 32, 21, 11),
            "route_lanes": torch.ones(batch, 25, 20, 12),
            "lanes": torch.ones(batch, 70, 20, 12),
            "lanes_speed_limit": torch.zeros(batch, 70, 1),
            "lanes_has_speed_limit": torch.zeros(batch, 70, 1, dtype=torch.bool),
            "static_objects": torch.zeros(batch, 5, 10),
        }

    @staticmethod
    def _conditioned_model():
        model = PrototypeFlowPlanner(PrototypeFlowTests._config()).eval()
        dit = model.decoder.decoder.dit
        with torch.no_grad():
            for block in dit.blocks:
                torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.02)
                torch.nn.init.normal_(block.adaLN_modulation[-1].bias, std=0.02)
            torch.nn.init.normal_(dit.final_layer.adaLN_modulation[-1].weight, std=0.02)
            torch.nn.init.normal_(dit.final_layer.adaLN_modulation[-1].bias, std=0.02)
            torch.nn.init.normal_(dit.final_layer.proj[-1].weight, std=0.02)
            torch.nn.init.zeros_(dit.final_layer.proj[-1].bias)
        return model

    def test_generate_integrates_nonconstant_velocity_and_keeps_current_condition(self):
        model = PrototypeFlowPlanner(self._config()).eval()
        current = torch.tensor([[0.3, -0.2, 0.1, 0.4]])
        condition = (torch.zeros(1, 2, 12), torch.zeros(1, 25, 20, 12), current)
        z = torch.full((1, 12, 4), 0.2)
        calls = []

        def velocity(cond, x, t):
            calls.append((t.detach().clone(), cond[2].detach().clone()))
            return x * 0.25 + t[:, None, None] + cond[2][:, None, :1] * 0.1

        expected = z.clone()
        for i in range(model.flow_steps):
            t = torch.full((1,), i / model.flow_steps)
            expected = expected + (expected * 0.25 + t[:, None, None] + current[:, None, :1] * 0.1) / model.flow_steps
        with patch.object(model, "_velocity", side_effect=velocity):
            result = model.generate(condition, z)
        torch.testing.assert_close(result, model.denormalize_target(expected))
        self.assertEqual(len(calls), model.flow_steps)
        for i, (time, prefix) in enumerate(calls):
            torch.testing.assert_close(time, torch.full((1,), i / model.flow_steps))
            torch.testing.assert_close(prefix, current)

    def test_dit_receives_observed_agent_prefixes_at_every_step(self):
        model = PrototypeFlowPlanner(self._config()).eval()
        inputs = self._inputs()
        inputs["ego_current_state"][0, :4] = torch.tensor([0., 0., 1., 0.])
        inputs["neighbor_agents_past"][0, 0, -1, :4] = torch.tensor([2., 1., 0., 1.])
        condition = model.condition(inputs)
        received = []

        def capture(module, args):
            received.append((args[0][:, :, :4].detach(), args[4]))

        handle = model.decoder.decoder.dit.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():
                model.generate(condition, torch.randn(1, 12, 4))
        finally:
            handle.remove()
        self.assertEqual(len(received), model.flow_steps)
        for prefix, mask in received:
            torch.testing.assert_close(prefix[:, 0], inputs["ego_current_state"][:, :4])
            torch.testing.assert_close(prefix[:, 1:], inputs["neighbor_agents_past"][:, :10, -1, :4])
            self.assertFalse(mask[0, 0])
            self.assertTrue(mask[0, 1:].all())

    def test_real_masked_loss_gradients_and_optimizer_step(self):
        torch.manual_seed(17)
        model = self._conditioned_model()
        inputs = self._inputs(batch=2)
        y = torch.randn(2, 12, 4)
        mask = torch.ones(2, 12, dtype=torch.bool)
        mask[:, -3:] = False
        padded = y.clone()
        padded[:, -3:] = 1000

        torch.manual_seed(29)
        loss, _, _ = model.source_losses(inputs, y, mask)
        torch.manual_seed(29)
        padded_loss, _, _ = model.source_losses(inputs, padded, mask)
        torch.testing.assert_close(loss, padded_loss)

        model.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(model.bank.centers.grad)
        self.assertGreater(float(model.bank.centers.grad.norm()), 0.)
        output_weight = model.decoder.decoder.dit.final_layer.proj[-1].weight
        self.assertIsNotNone(output_weight.grad)
        self.assertGreater(float(output_weight.grad.norm()), 0.)
        before = model.bank.centers.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.bank.centers))

    def test_latent_prototype_noise_and_condition_change_generation(self):
        model = self._conditioned_model()
        inputs = self._inputs()
        condition = model.condition(inputs)
        k = torch.tensor([1])
        u = torch.full((1, model.bank.centers.shape[-1]), 0.2)
        epsilon = torch.zeros(1, 12, 4)
        baseline = model.generate(condition, model.bank(k, u, epsilon))
        changed_k = model.generate(condition, model.bank(torch.tensor([2]), u, epsilon))
        changed_u = model.generate(condition, model.bank(k, u + 0.4, epsilon))
        changed_epsilon = model.generate(condition, model.bank(k, u, epsilon + 0.5))
        changed_inputs = self._inputs()
        changed_inputs["ego_current_state"][:, :4] = torch.tensor([0.4, -0.3, 0.8, 0.2])
        changed_inputs["route_lanes"] = changed_inputs["route_lanes"] * 0.4
        changed_condition = model.condition(changed_inputs)
        changed_condition_output = model.generate(changed_condition, model.bank(k, u, epsilon))
        for value in (changed_k, changed_u, changed_epsilon, changed_condition_output):
            self.assertFalse(torch.allclose(baseline, value))

        parameters = list(model.parameters())
        requires_grad = [parameter.requires_grad for parameter in parameters]
        model.requires_grad_(False)
        latent = torch.zeros(1, model.bank.centers.shape[-1], requires_grad=True)
        generated = model.generate(condition, model.bank(k, latent, epsilon))
        generated.square().sum().backward()
        self.assertIsNotNone(latent.grad)
        self.assertGreater(float(latent.grad.norm()), 0.)
        for parameter, state in zip(parameters, requires_grad):
            parameter.requires_grad_(state)

    def test_inversion_improves_both_sides_for_best_shared_planted_latent(self):
        # Both targets are generated from one known nonzero latent and epsilon, under distinct scenes.
        torch.manual_seed(41)
        model = self._conditioned_model()
        car_inputs = self._inputs()
        dog_inputs = self._inputs()
        car_inputs["ego_current_state"][:, :4] = torch.tensor([0.1, 0.0, 1.0, 0.0])
        dog_inputs["ego_current_state"][:, :4] = torch.tensor([-0.2, 0.1, 0.0, 1.0])
        dog_inputs["route_lanes"] = dog_inputs["route_lanes"] * 0.35
        car_condition, dog_condition = model.condition(car_inputs), model.condition(dog_inputs)
        planted_k = 1
        planted_u = torch.tensor([[0.6, -0.4, 0.3]])
        seed = 53
        epsilon = torch.randn(4, 12, 4, generator=torch.Generator().manual_seed(seed))[planted_k:planted_k + 1]
        planted_z = model.bank(torch.tensor([planted_k]), planted_u, epsilon)
        car_y = model.generate(car_condition, planted_z).detach()
        dog_y = model.generate(dog_condition, planted_z).detach()
        self.assertFalse(torch.allclose(car_y, dog_y))
        mask = torch.ones(1, 12, dtype=torch.bool)

        result = invert_pair(
            model, (car_inputs, car_y, mask), (dog_inputs, dog_y, mask),
            steps=35, lr=0.05, regularization=1e-4, temperature=0.2,
            generator=torch.Generator().manual_seed(seed), chunk_size=4,
        )
        diagnostics = result["diagnostics"]
        best = int(diagnostics["pair_final_normalized_error"].argmin())
        self.assertEqual(result["prototype_weights"].shape, (4,))
        self.assertEqual(result["latent_offsets"].shape, (4, 3))
        self.assertEqual(diagnostics["car_initial_normalized_error"].shape, (4,))
        self.assertEqual(diagnostics["dog_initial_normalized_error"].shape, (4,))
        torch.testing.assert_close(result["prototype_weights"].sum(), torch.tensor(1.))
        self.assertLess(diagnostics["car_final_normalized_error"][best],
                        diagnostics["car_initial_normalized_error"][best])
        self.assertLess(diagnostics["dog_final_normalized_error"][best],
                        diagnostics["dog_initial_normalized_error"][best])

    def test_joint_prototype_loss_center_gradient_matches_fixed_posterior_reconstruction(self):
        torch.manual_seed(83)
        model = self._conditioned_model()
        model.requires_grad_(False)
        model.bank.centers.requires_grad_(True)
        car_inputs, dog_inputs = self._inputs(), self._inputs()
        dog_inputs["route_lanes"] = dog_inputs["route_lanes"] * 0.6
        car_y, dog_y = torch.randn(1, 12, 4), torch.randn(1, 12, 4)
        car_mask, dog_mask = torch.ones(1, 12, dtype=torch.bool), torch.ones(1, 12, dtype=torch.bool)
        car_mask[:, -3:] = False
        dog_mask[:, -5:] = False
        car_batch, dog_batch = (car_inputs, car_y, car_mask), (dog_inputs, dog_y, dog_mask)
        kwargs = dict(steps=2, lr=0.03, regularization=0.01, temperature=0.7, chunk_size=3)
        fitted = invert_pair(model, car_batch, dog_batch, generator=torch.Generator().manual_seed(89), **kwargs)

        ids = torch.arange(len(model.bank.centers))
        z = model.bank(ids, fitted["latent_offsets"], fitted["epsilon"])
        expected = 0.
        for inputs, target, mask in (car_batch, dog_batch):
            condition = tuple(v.expand(len(ids), *v.shape[1:]) for v in model.condition(inputs))
            pred = model.normalize_target(model.generate(condition, z))
            error = (pred - model.normalize_target(target))[:, mask[0]].square().sum(-1).mean(-1)
            expected = expected + (error * fitted["prototype_weights"]).sum()
        expected.backward()
        expected_grad = model.bank.centers.grad.detach().clone()
        model.zero_grad(set_to_none=True)

        actual = joint_prototype_loss(
            model, car_batch, dog_batch,
            generator=torch.Generator().manual_seed(89), **kwargs,
        )
        actual.backward()
        torch.testing.assert_close(actual, expected.detach())
        torch.testing.assert_close(model.bank.centers.grad, expected_grad)
        self.assertGreater(float(model.bank.centers.grad.norm()), 0.)
        for name, parameter in model.named_parameters():
            if name != "bank.centers":
                self.assertIsNone(parameter.grad, name)

    def test_joint_pair_loss_trains_zero_velocity_head_and_bank_and_returns_routing(self):
        torch.manual_seed(97)
        model = self._conditioned_model()
        head = model.decoder.decoder.dit.final_layer.proj[-1]
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        model.requires_grad_(False)
        model.bank.centers.requires_grad_(True)
        head.requires_grad_(True)
        car_inputs, dog_inputs = self._inputs(), self._inputs()
        dog_inputs["route_lanes"] = dog_inputs["route_lanes"] * 0.7
        car_y, dog_y = torch.randn(1, 12, 4), torch.randn(1, 12, 4)
        mask = torch.ones(1, 12, dtype=torch.bool)
        loss, dog_features, weights = joint_prototype_loss(
            model, (car_inputs, car_y, mask), (dog_inputs, dog_y, mask),
            steps=2, lr=0.03, regularization=0.01, temperature=0.7,
            generator=torch.Generator().manual_seed(101), chunk_size=2, return_routing=True,
        )
        self.assertEqual(dog_features.shape, (1, model.features(model.condition(dog_inputs)).shape[-1]))
        self.assertEqual(weights.shape, (1, len(model.bank.centers)))
        self.assertEqual(dog_features.device, model.bank.centers.device)
        self.assertEqual(weights.device, model.bank.centers.device)
        self.assertTrue(dog_features.requires_grad is False)
        self.assertTrue(weights.requires_grad is False)
        self.assertTrue((weights > 0).all())
        torch.testing.assert_close(weights.sum(-1), torch.ones(1))
        loss.backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertGreater(float(head.weight.grad.norm()), 0.)
        self.assertIsNotNone(model.bank.centers.grad)
        self.assertGreater(float(model.bank.centers.grad.norm()), 0.)
        trainable = {id(model.bank.centers), id(head.weight), id(head.bias)}
        for name, parameter in model.named_parameters():
            if id(parameter) not in trainable:
                self.assertIsNone(parameter.grad, name)

    def test_deployment_memory_routing_and_future_independence(self):
        torch.manual_seed(67)
        model = self._conditioned_model()
        inputs = self._inputs()
        self.assertFalse({"trajectory", "target", "future_trajectory"} & inputs.keys())
        features = model.features(model.condition(inputs))
        count, dim = model.bank.centers.shape
        labels = torch.zeros(1, count)
        labels[0, 0] = 1
        memory = {
            "scene_features": features.detach().clone(),
            "prototype_weights": labels,
            "latent_offsets": torch.zeros(1, count, dim),
            "row_weights": torch.ones(1),
        }
        with torch.no_grad():
            model.router.prior.weight.zero_()
            model.router.prior.bias.zero_()
        retrieved, _ = model.router(features, memory)
        prior, _ = model.router(features, None)
        self.assertGreater(float(retrieved[0, 0]), float(prior[0, 0]))
        far, _ = model.router(features + 1e4, memory)
        torch.testing.assert_close(far, model.router(features + 1e4, None)[0], atol=1e-6, rtol=1e-5)

        model.memory = memory
        model.eval()
        torch.manual_seed(71)
        _, deployed = model(inputs)
        poisoned = {**inputs, "trajectory": torch.full((1, 12, 4), float("nan")),
                    "target": torch.full((1, 12, 4), float("nan")),
                    "future_trajectory": torch.full((1, 12, 4), float("nan"))}
        torch.manual_seed(71)
        _, with_poison = model(poisoned)
        torch.testing.assert_close(deployed["prediction"], with_poison["prediction"])

        from scripts.evaluate_transfer import load_navigation_planner

        config = self._config()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "adapted.pt"
            args = {"planner": "prototype_flow"}
            torch.save({"model": model.state_dict(), "model_args": args, "support_memory": memory}, ckpt)
            loaded = load_navigation_planner(config, args, ckpt, "model", "support_memory")
            torch.manual_seed(71)
            torch.testing.assert_close(loaded(inputs)[1]["prediction"], deployed["prediction"])
            self.assertIsNone(load_navigation_planner(config, args, ckpt, "model", "prior").memory)
            torch.save({"model": model.state_dict(), "model_args": args}, ckpt)
            with self.assertRaisesRegex(ValueError, "adapted checkpoint"):
                load_navigation_planner(config, args, ckpt, "model", "support_memory")


if __name__ == "__main__":
    unittest.main()
