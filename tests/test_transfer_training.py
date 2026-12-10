import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.train_transfer import (
    SPLSelection,
    load_pretrained,
    restore_training_state,
    transfer_step,
    validate_navigation_rows,
)
from engine.training_utils import dp_loss


class IdentityNormalizer:
    def __call__(self, x):
        return x

    def inverse(self, x):
        return x


class ToyPlanner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.5, 0.3, 0.2, 0.1]))
        self.decoder = SimpleNamespace(decoder=SimpleNamespace(_future_len=80, _predicted_neighbor_num=0))
        self.sde = SimpleNamespace(marginal_prob=lambda x, t: (x, t * 0.1))
        self.sample_calls = 0

    def forward(self, inputs):
        return {}, {"score": inputs["sampled_trajectories"] * self.weight}

    def sample(self, inputs, initial_noise, with_grad=False):
        self.sample_calls += 1
        assert not self.training and with_grad
        increments = initial_noise * self.weight + inputs["ego_current_state"][:, None, None, :4] * self.weight
        return torch.cat((increments[..., :2].cumsum(2), increments[..., 2:]), -1)


class ToyDataset:
    def __init__(self):
        self.reads = []

    def get_sample(self, sample_id):
        self.reads.append(sample_id)
        state = torch.tensor([1., 0.2, 0., 0.]) if sample_id == "dog" else torch.tensor([0.3, 1., 0., 0.])
        target = torch.ones(80, 4)
        target[:, :2] *= torch.arange(1, 81)[:, None] * 0.1
        return {"ego_current_state": state}, target, torch.ones(80, dtype=torch.bool)

    def frame_yaw(self, sample_id):
        return torch.tensor(0.)


class ResumePlanner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.25]))

    def cuda(self):
        return self


class ResumeDataset:
    def __init__(self):
        self.support_ids = ["support"]
        self.pairs = [{"car_sample_id": f"source-{i}"} for i in range(5)]

    def sample_epoch(self, _rng):
        return [{"dog_sample_id": f"task-{i}", "car_sample_id": f"source-{i}", "record_id": i}
                for i in range(5)]


class PrototypeTrainModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bank = torch.nn.Module()
        self.bank.centers = torch.nn.Parameter(torch.tensor([[1.], [2.]]))
        self.encoder = torch.nn.Linear(1, 1, bias=False)
        self.decoder = torch.nn.Module()
        self.decoder.decoder = torch.nn.Module()
        self.decoder.decoder.dit = torch.nn.Linear(1, 1, bias=False)
        self.router = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.encoder.weight.fill_(3.)
            self.decoder.decoder.dit.weight.fill_(4.)
            self.router.weight.fill_(5.)

    def cuda(self):
        return self


def navigation_rows(sample_ids, seeds, spl):
    return [{"sample_id": sample_id, "inference_seed": seed, "spl": spl,
             "success": 1, "collision": 0, "goal_progress": 1.,
             "stuck": 0, "route_failure": 0,
             "included_in_denominator": True, "input_failure": None}
            for seed in seeds for sample_id in sample_ids]


def make_adam_checkpoint(folder, method="align", epoch=2, updates=10):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.01)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        model(torch.tensor([[1., -2.]])).square().mean().backward()
        optimizer.step()
    checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "model_args": {}, "method": method, "epoch": epoch,
                  "target_updates": updates}
    path = Path(folder) / "resume.pt"
    torch.save(checkpoint, path)
    return path


class TransferTrainingTests(unittest.TestCase):
    def test_dp_loss_uses_ego_target_mask_and_mask_count(self):
        class DummySDE:
            def marginal_prob(self, x, t):
                return x, torch.zeros_like(t)

        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sde = DummySDE()

            def forward(self, inputs):
                assert tuple(inputs["sampled_trajectories"].shape) == (1, 2, 4, 4)
                return None, {"score": torch.full_like(inputs["sampled_trajectories"], 2.)}

        config = SimpleNamespace(predicted_neighbor_num=1, future_len=3,
                                 state_normalizer=IdentityNormalizer())
        target = torch.tensor([[[1., 0., 0., 0.], [3., 0., 0., 0.], [100., 0., 0., 0.]]])
        loss = dp_loss(Stub(), config, {"ego_current_state": torch.zeros(1, 10)}, target,
                       torch.tensor([[1., 1., 0.]]))
        self.assertAlmostEqual(float(loss), 13.)

    def test_spl_ties_do_not_replace_checkpoint_or_reset_patience(self):
        selector = SPLSelection(min_epochs=30, patience=2)
        self.assertEqual(selector.update(5, .7), (True, False))
        selector.update(25, .6)
        self.assertEqual(selector.stale, 0)
        self.assertEqual(selector.update(30, .7), (False, False))
        self.assertEqual(selector.update(35, .7), (False, True))
        self.assertEqual(selector.best, {"epoch": 5, "spl": .7})
        self.assertEqual(selector.update(40, .8), (True, False))
        self.assertEqual(selector.stale, 0)
        with self.assertRaises(ValueError):
            selector.update(45, float("nan"))

    def test_explicit_checkpoint_branch_and_strict_architecture(self):
        model = torch.nn.Linear(2, 1)
        weights = {k: torch.full_like(v, 2.) for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            torch.save({"model": model.state_dict(), "ema_state_dict": weights}, path)
            load_pretrained(model, path, "ema_state_dict", {})
            self.assertTrue(all(torch.equal(v, weights[k]) for k, v in model.state_dict().items()))
            with self.assertRaises(ValueError):
                load_pretrained(model, path, "missing", {})
            with self.assertRaises(RuntimeError):
                load_pretrained(torch.nn.Linear(3, 1), path, "model", {})

    def test_resume_restores_adamw_moments_step_and_reduced_learning_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = make_adam_checkpoint(folder)
            resumed = torch.nn.Linear(2, 1)
            checkpoint = load_pretrained(resumed, path, "model", {})
            optimizer = torch.optim.AdamW(resumed.parameters(), lr=.2, weight_decay=.01)
            epoch, updates = restore_training_state(optimizer, checkpoint, "align", 6, .001)

            reference = torch.nn.Linear(2, 1)
            reference.load_state_dict(checkpoint["model"])
            reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.2, weight_decay=.01)
            reference_optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer"]))
            for group in reference_optimizer.param_groups:
                group["lr"] = group["initial_lr"] = .001

            self.assertEqual((epoch, updates), (2, 10))
            self.assertEqual(optimizer.param_groups[0]["lr"], .001)
            self.assertEqual(optimizer.param_groups[0]["initial_lr"], .001)
            for state, reference_state in zip(optimizer.state.values(), reference_optimizer.state.values()):
                self.assertTrue(torch.equal(state["step"], reference_state["step"]))
                self.assertTrue(torch.equal(state["exp_avg"], reference_state["exp_avg"]))
                self.assertTrue(torch.equal(state["exp_avg_sq"], reference_state["exp_avg_sq"]))

            batch = torch.tensor([[.5, 1.5]])
            for model, opt in ((resumed, optimizer), (reference, reference_optimizer)):
                opt.zero_grad(set_to_none=True)
                model(batch).square().mean().backward()
                opt.step()
            for value, reference_value in zip(resumed.parameters(), reference.parameters()):
                torch.testing.assert_close(value, reference_value)
            for state, reference_state in zip(optimizer.state.values(), reference_optimizer.state.values()):
                torch.testing.assert_close(state["exp_avg"], reference_state["exp_avg"])
                torch.testing.assert_close(state["exp_avg_sq"], reference_state["exp_avg_sq"])

    def test_resume_cosine_uses_remaining_epochs_and_does_not_rise_from_minimum(self):
        with tempfile.TemporaryDirectory() as folder:
            path = make_adam_checkpoint(folder)
            checkpoint = torch.load(path, map_location="cpu")
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.2)
            epoch, _ = restore_training_state(optimizer, checkpoint, "align", 4, .02)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=4 - epoch, eta_min=.005)
            self.assertEqual(scheduler.T_max, 2)
            optimizer.step()
            scheduler.step()
            self.assertGreater(optimizer.param_groups[0]["lr"], .005)
            optimizer.step()
            scheduler.step()
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], .005)

            at_min = torch.optim.AdamW([torch.nn.Parameter(torch.tensor(1.))], lr=.005)
            at_min.param_groups[0]["initial_lr"] = .005
            minimum_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(at_min, T_max=2, eta_min=.005)
            for _ in range(2):
                at_min.step()
                minimum_scheduler.step()
                self.assertAlmostEqual(at_min.param_groups[0]["lr"], .005)

    def test_resume_main_reuses_baseline_and_completes_remaining_epochs(self):
        for early_stop, patience in ((False, 8), (True, 1)):
            with self.subTest(early_stop=early_stop), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                checkpoint_dir = root / "checkpoint"
                checkpoint_dir.mkdir()
                args_path = root / "args.json"
                args_path.write_text(json.dumps({"planner": "dp", "diffusion_model_type": "x_start"}))
                model = ResumePlanner()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=1e-4)
                optimizer.zero_grad(set_to_none=True)
                model.weight.square().sum().backward()
                optimizer.step()
                checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "model_args": json.loads(args_path.read_text()), "method": "align",
                              "epoch": 2, "target_updates": 10}
                checkpoint_path = checkpoint_dir / "last.pt"
                torch.save(checkpoint, checkpoint_path)
                records = [{"sample_id": "frozen-task"}]
                baseline = navigation_rows(["frozen-task"], [11, 23, 47], .7)
                (checkpoint_dir / "validation_epoch_2.json").write_text(json.dumps(baseline))
                output = root / "resumed"
                validation_calls = []
                pairs = ResumeDataset()

                def evaluate(_model, _config, eval_records, _navigation, seeds):
                    validation_calls.append((len(eval_records), tuple(seeds)))
                    rows = navigation_rows(["frozen-task"], seeds, .5)
                    return rows, {"spl": .5, "episodes": len(rows)}

                argv = ["train_transfer.py", "--method", "align", "--cache", "unused",
                        "--pairs", "unused", "--args", str(args_path), "--checkpoint", str(checkpoint_path),
                        "--checkpoint-weights", "model", "--resume", "--val-navigation-manifest", "unused",
                        "--scenario-root", "unused", "--map-root", "unused", "--output", str(output),
                        "--code-commit", "test", "--max-epochs", "4", "--min-epochs", "1",
                        "--navigation-every-epochs", "1", "--early-stop-patience", str(patience),
                        "--learning-rate", ".002", "--min-learning-rate", ".001"]
                if not early_stop:
                    argv.append("--no-early-stop")

                generator_factory = torch.Generator
                with patch("sys.argv", argv), \
                     patch("torch.Generator", side_effect=lambda device=None:
                           generator_factory(device="cpu")), \
                     patch("scripts.train_transfer.PairedTransferDataset", return_value=pairs), \
                     patch("utils.config.Config", return_value=SimpleNamespace(
                         observation_normalizer=IdentityNormalizer())), \
                     patch("scripts.evaluate_transfer.load_native_tasks", return_value=records), \
                     patch("evaluation.native_navigation.NavigationMap", return_value=object()), \
                     patch("scripts.evaluate_transfer.validate_native_map"), \
                     patch("scripts.evaluate_transfer.evaluate_native", side_effect=evaluate), \
                     patch("models.diffusion.planner.Diffusion_Planner", side_effect=lambda _config: ResumePlanner()), \
                     patch("scripts.train_transfer.transfer_step", side_effect=lambda current, *_a, **_kw:
                           (current.weight.square().sum(), {"target_loss": 0., "source_loss": 0., "mmd": 0.})):
                    from scripts.train_transfer import main
                    with redirect_stdout(io.StringIO()):
                        main()

                metrics = json.loads((output / "metrics.json").read_text())
                saved_best = torch.load(output / "navigation_best.pt", map_location="cpu")
                self.assertEqual(metrics["status"], "complete")
                self.assertEqual(metrics["best"]["epoch"], 2)
                self.assertEqual(saved_best["epoch"], 2)
                self.assertEqual(metrics["target_updates"], 20 if not early_stop else 15)
                self.assertEqual(metrics["navigation_history"][0]["epoch"], 2)
                self.assertFalse((output / "zero_shot.json").exists())
                self.assertEqual(len(validation_calls), 2 if not early_stop else 1)
                self.assertTrue(all(call == (1, (11, 23, 47)) for call in validation_calls))
                self.assertEqual(metrics["epoch"], 4 if not early_stop else 3)
                self.assertEqual(metrics["stop_reason"], "max_epochs" if not early_stop else "navigation_patience")

    def test_resume_baseline_rejects_missing_seed_and_input_failure(self):
        records = [{"sample_id": "first"}, {"sample_id": "second"}]
        seeds = [11, 23, 47]
        rows = navigation_rows([record["sample_id"] for record in records], seeds, .6)
        with self.assertRaisesRegex(ValueError, "every task/seed"):
            validate_navigation_rows(rows[:len(seeds)], records, seeds)
        with self.assertRaisesRegex(ValueError, "every task/seed"):
            validate_navigation_rows(rows[:-1], records, seeds)
        rows[0]["included_in_denominator"] = False
        rows[0]["input_failure"] = "missing route"
        with self.assertRaisesRegex(ValueError, "input failure"):
            validate_navigation_rows(rows, records, seeds)

    def test_alignment_adds_gradient_without_changing_supervision_rng(self):
        config = SimpleNamespace(predicted_neighbor_num=0, future_len=80,
                                 observation_normalizer=IdentityNormalizer(),
                                 state_normalizer=IdentityNormalizer(), planning_hybrid_loss=.01)
        pair = {"dog_sample_id": "dog", "car_sample_id": "car", "comparison_horizons": [61, 17]}
        joint = ToyPlanner()
        align = copy.deepcopy(joint)
        torch.manual_seed(11)
        loss_joint, metrics_joint = transfer_step(joint, config, ToyDataset(), pair, "joint",
                                                  torch.Generator().manual_seed(7))
        rng_joint = torch.get_rng_state()
        loss_joint.backward()
        torch.manual_seed(11)
        loss_align, metrics_align = transfer_step(align, config, ToyDataset(), pair, "align",
                                                  torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(rng_joint, torch.get_rng_state()))
        self.assertEqual(metrics_joint["target_loss"], metrics_align["target_loss"])
        self.assertEqual(metrics_joint["source_loss"], metrics_align["source_loss"])
        self.assertGreater(metrics_align["mmd"], 0.)
        self.assertAlmostEqual(float(loss_align - loss_joint), metrics_align["mmd"], places=5)
        loss_align.backward()
        self.assertFalse(torch.equal(joint.weight.grad, align.weight.grad))
        self.assertEqual(align.sample_calls, 2)
        self.assertTrue(align.training)
        dataset = ToyDataset()
        fft = ToyPlanner()
        _, metrics = transfer_step(fft, config, dataset, pair, "fft", torch.Generator())
        self.assertEqual(dataset.reads, ["dog"])
        self.assertEqual(metrics["source_loss"], 0.)
        self.assertEqual(metrics["mmd"], 0.)
        self.assertEqual(fft.sample_calls, 0)

    def test_prototype_joint_reconstructs_reviewed_prefix_and_replays_full_source_mask(self):
        class PrototypeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bank = SimpleNamespace(centers=torch.nn.Parameter(torch.ones(2, 1)))
                self.register_parameter("centers", self.bank.centers)
                self.replay = None

            def source_losses(self, inputs, target, mask):
                self.replay = (target.detach().clone(), mask.detach().clone())
                return self.centers.sum(), None, None

        model = PrototypeModel()
        config = SimpleNamespace(planner="prototype_flow", observation_normalizer=IdentityNormalizer())
        pair = {"dog_sample_id": "dog", "car_sample_id": "car",
                "comparison_horizons": [61, 17]}
        inversion = {"steps": 3, "lr": .04, "regularization": .02,
                     "temperature": .7, "chunk_size": 2}
        captured = {}

        def joint_loss(_model, car, dog, *, generator, train_condition, **kwargs):
            self.assertFalse(train_condition)
            captured.update(car=car, dog=dog, generator=generator, inversion=kwargs)
            return _model.centers.square().sum()

        with patch("scripts.train_transfer.joint_prototype_loss", side_effect=joint_loss):
            loss, metrics = transfer_step(model, config, ToyDataset(), pair, "joint",
                                          torch.Generator().manual_seed(29), inversion=inversion)

        self.assertEqual(captured["inversion"], inversion)
        self.assertEqual(captured["car"][0]["ego_current_state"].shape[0], 1)
        self.assertEqual(captured["dog"][0]["ego_current_state"].shape[0], 1)
        self.assertTrue(torch.equal(captured["car"][2], torch.arange(80)[None] < 17))
        self.assertTrue(torch.equal(captured["dog"][2], torch.arange(80)[None] < 61))
        self.assertTrue(model.replay[1].all())
        self.assertEqual(model.replay[1].shape, (1, 80))
        self.assertEqual(metrics["source_loss"], 2.)
        self.assertTrue(torch.isfinite(loss))

    def test_prototype_fft_uses_only_target_and_prior_losses_without_pair_fields(self):
        class Router(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([0.2, -0.1]))
                self.call = None

            def forward(self, features, memory):
                self.call = (features, memory)
                return self.logits.softmax(-1).unsqueeze(0), None

        class PrototypeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.target_parameter = torch.nn.Parameter(torch.tensor(2.))
                self.router = Router()
                self.source_call = None

            def source_losses(self, inputs, target, mask):
                self.source_call = (inputs, target, mask)
                return self.target_parameter.square(), inputs["ego_current_state"][:, :1], \
                    torch.tensor([[0.75, 0.25]])

        dataset = ToyDataset()
        model = PrototypeModel()
        config = SimpleNamespace(planner="prototype_flow", observation_normalizer=IdentityNormalizer())
        loss, metrics = transfer_step(model, config, dataset, {"dog_sample_id": "dog"}, "fft",
                                      torch.Generator())
        prior = model.router.logits.softmax(-1)
        expected_prior_loss = -(torch.tensor([0.75, 0.25]) * prior.log()).sum()
        self.assertEqual(dataset.reads, ["dog"])
        self.assertIsNotNone(model.source_call)
        self.assertEqual(model.router.call[1], None)
        self.assertTrue(torch.equal(model.router.call[0], model.source_call[0]["ego_current_state"][:, :1]))
        self.assertAlmostEqual(float(loss), float(model.target_parameter.square() + expected_prior_loss), places=6)
        self.assertAlmostEqual(metrics["target_loss"], 4., places=6)
        self.assertAlmostEqual(metrics["prior_loss"], float(expected_prior_loss), places=6)
        loss.backward()
        torch.testing.assert_close(model.target_parameter.grad, torch.tensor(4.))
        torch.testing.assert_close(model.router.logits.grad, prior.detach() - torch.tensor([0.75, 0.25]))

    def test_prototype_joint_training_saves_center_updates_in_navigation_best(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args_path = root / "args.json"
            args_path.write_text(json.dumps({"planner": "prototype_flow"}))
            source = PrototypeTrainModel()
            checkpoint_path = root / "source.pt"
            torch.save({"model": source.state_dict(), "model_args": {"planner": "prototype_flow"}},
                       checkpoint_path)
            output = root / "joint"
            argv = ["train_transfer.py", "--method", "joint", "--cache", "unused", "--pairs", "unused",
                    "--args", str(args_path), "--checkpoint", str(checkpoint_path),
                    "--checkpoint-weights", "model", "--val-navigation-manifest", "unused",
                    "--scenario-root", "unused", "--map-root", "unused", "--output", str(output),
                    "--code-commit", "test", "--max-epochs", "1", "--min-epochs", "1",
                    "--navigation-every-epochs", "1", "--inversion-steps", "3", "--latent-lr", ".04",
                    "--regularization", ".02", "--temperature", ".7", "--chunk-size", "2"]
            checked = []

            def transfer(model, _config, _dataset, _pair, _method, _rng, **kwargs):
                checked.append((model.training, [(name, p.requires_grad) for name, p in model.named_parameters()], kwargs))
                return model.bank.centers.square().sum(), {"pair_loss": 1., "source_loss": 1.}

            def validate(*_args):
                return navigation_rows(["task"], [11, 23, 47], .8), {"spl": .8, "episodes": 3}

            generator_factory = torch.Generator
            with patch("sys.argv", argv), \
                 patch("torch.Generator", side_effect=lambda device=None: generator_factory(device="cpu")), \
                 patch("scripts.train_transfer.PairedTransferDataset", return_value=ResumeDataset()), \
                 patch("utils.config.Config", return_value=SimpleNamespace(planner="prototype_flow")), \
                 patch("scripts.evaluate_transfer.load_native_tasks", return_value=[{"sample_id": "task"}]), \
                 patch("evaluation.native_navigation.NavigationMap", return_value=object()), \
                 patch("scripts.evaluate_transfer.validate_native_map"), \
                 patch("scripts.train_transfer.strict_navigation_validate", side_effect=validate), \
                 patch("models.diffusion.prototype_flow.PrototypeFlowPlanner", side_effect=lambda _config: PrototypeTrainModel()), \
                 patch("scripts.train_transfer.transfer_step", side_effect=transfer), \
                 patch("scripts.train_transfer.record_source_snapshot", return_value="test"):
                from scripts.train_transfer import main
                with redirect_stdout(io.StringIO()):
                    main()

            best = torch.load(output / "navigation_best.pt", map_location="cpu")
            run = json.loads((output / "run.json").read_text())
            self.assertEqual(best["method"], "joint")
            self.assertEqual(best["prototype_center_updates"], 5)
            self.assertFalse(torch.equal(best["model"]["bank.centers"], source.bank.centers))
            torch.testing.assert_close(best["model"]["encoder.weight"], source.encoder.weight)
            self.assertEqual(best["target_updates"], 5)
            self.assertEqual(checked[0][0], False)
            self.assertEqual(dict(checked[0][1]), {"bank.centers": True, "encoder.weight": False,
                                                   "decoder.decoder.dit.weight": False, "router.weight": False})
            self.assertEqual(checked[0][2]["inversion"], {"steps": 3, "lr": .04,
                                                              "regularization": .02,
                                                              "temperature": .7, "chunk_size": 2})
            self.assertEqual(run["trainable_parameters"], ["bank.centers"])

    def test_prototype_joint_backbone_scope_trains_components_and_keeps_router_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args_path = root / "args.json"
            args_path.write_text(json.dumps({"planner": "prototype_flow"}))
            source = PrototypeTrainModel()
            checkpoint_path = root / "source.pt"
            torch.save({"model": source.state_dict(), "model_args": {"planner": "prototype_flow"}},
                       checkpoint_path)
            output = root / "joint"
            argv = ["train_transfer.py", "--method", "joint", "--joint-backbone", "--cache", "unused",
                    "--pairs", "unused", "--args", str(args_path), "--checkpoint", str(checkpoint_path),
                    "--checkpoint-weights", "model", "--val-navigation-manifest", "unused",
                    "--scenario-root", "unused", "--map-root", "unused", "--output", str(output),
                    "--code-commit", "test", "--max-epochs", "1", "--min-epochs", "1",
                    "--navigation-every-epochs", "1"]
            checked = []

            def transfer(model, _config, _dataset, _pair, _method, _rng, **kwargs):
                checked.append((model.training, {name: p.requires_grad for name, p in model.named_parameters()}, kwargs))
                loss = sum(parameter.square().sum() for parameter in model.parameters() if parameter.requires_grad)
                return loss, {"pair_loss": 1., "source_loss": 1.}

            def validate(*_args):
                return navigation_rows(["task"], [11, 23, 47], .8), {"spl": .8, "episodes": 3}

            generator_factory = torch.Generator
            with patch("sys.argv", argv), \
                 patch("torch.Generator", side_effect=lambda device=None: generator_factory(device="cpu")), \
                 patch("scripts.train_transfer.PairedTransferDataset", return_value=ResumeDataset()), \
                 patch("utils.config.Config", return_value=SimpleNamespace(planner="prototype_flow")), \
                 patch("scripts.evaluate_transfer.load_native_tasks", return_value=[{"sample_id": "task"}]), \
                 patch("evaluation.native_navigation.NavigationMap", return_value=object()), \
                 patch("scripts.evaluate_transfer.validate_native_map"), \
                 patch("scripts.train_transfer.strict_navigation_validate", side_effect=validate), \
                 patch("models.diffusion.prototype_flow.PrototypeFlowPlanner", side_effect=lambda _config: PrototypeTrainModel()), \
                 patch("scripts.train_transfer.transfer_step", side_effect=transfer), \
                 patch("scripts.train_transfer.record_source_snapshot", return_value="test"):
                from scripts.train_transfer import main
                with redirect_stdout(io.StringIO()):
                    main()

            best = torch.load(output / "navigation_best.pt", map_location="cpu")
            last = torch.load(output / "last.pt", map_location="cpu")
            run = json.loads((output / "run.json").read_text())
            expected = {"bank.centers", "encoder.weight", "decoder.decoder.dit.weight"}
            self.assertFalse(checked[0][0])
            self.assertEqual({name for name, value in checked[0][1].items() if value}, expected)
            self.assertFalse(checked[0][1]["router.weight"])
            self.assertTrue(checked[0][2]["joint_backbone"])
            for state in (best, last):
                self.assertTrue(state["joint_backbone"])
                for name in expected:
                    self.assertFalse(torch.equal(state["model"][name], source.state_dict()[name]))
                self.assertTrue(torch.equal(state["model"]["router.weight"], source.state_dict()["router.weight"]))
            self.assertEqual(set(run["trainable_parameters"]), expected)

    def test_adaptation_requires_joint_checkpoint_with_positive_center_updates(self):
        from scripts.adapt_prototype import main as adapt_main
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args_path = root / "args.json"
            model_args = {"planner": "prototype_flow"}
            args_path.write_text(json.dumps(model_args))
            source = PrototypeTrainModel()
            for metadata in ({}, {"method": "fft", "prototype_center_updates": 0}):
                with self.subTest(metadata=metadata):
                    checkpoint = root / "checkpoint.pt"
                    torch.save({"model": source.state_dict(), "model_args": model_args, **metadata}, checkpoint)
                    argv = ["adapt_prototype.py", "--args", str(args_path), "--checkpoint", str(checkpoint),
                            "--cache", "unused", "--pairs", "unused", "--output", str(root / "out")]
                    with patch("sys.argv", argv), \
                         patch("scripts.adapt_prototype.Config", return_value=SimpleNamespace(planner="prototype_flow")), \
                         patch("scripts.adapt_prototype.PrototypeFlowPlanner",
                               side_effect=lambda _config: PrototypeTrainModel()):
                        with self.assertRaises(SystemExit):
                            adapt_main()

    def test_adaptation_reinverts_all_86_pairs_from_selected_joint_checkpoint(self):
        from scripts.adapt_prototype import main as adapt_main
        from tests.test_paired_transfer_dataset import make_cache, make_pairs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args_path = root / "args.json"
            model_args = {"planner": "prototype_flow", "future_len": 80}
            args_path.write_text(json.dumps(model_args))
            cache = root / "cache.pt"
            pairs = root / "pairs.jsonl"
            torch.save(make_cache(), cache)
            pairs.write_text("".join(json.dumps(row) + "\n" for row in make_pairs()))
            checkpoint = root / "selected.pt"
            selected = PrototypeTrainModel().state_dict()
            selected["bank.centers"].add_(2.)
            torch.save({"model": selected, "model_args": model_args,
                        "method": "joint", "prototype_center_updates": 7}, checkpoint)
            output, inverted = root / "adapted", []

            def invert(model, car, dog, **kwargs):
                inverted.append((model, car, dog, kwargs))
                return {"scene_features": torch.ones(2), "prototype_weights": torch.ones(2) / 2,
                        "latent_offsets": torch.zeros(2, 1), "epsilon": torch.zeros(2, 80, 4),
                        "diagnostics": {"pair_final_normalized_error": torch.ones(2)}}

            argv = ["adapt_prototype.py", "--args", str(args_path), "--checkpoint", str(checkpoint),
                    "--cache", str(cache), "--pairs", str(pairs), "--output", str(output), "--device", "cpu"]
            with patch("sys.argv", argv), \
                 patch("scripts.adapt_prototype.Config", return_value=SimpleNamespace(
                     planner="prototype_flow", future_len=80, observation_normalizer=IdentityNormalizer())), \
                 patch("scripts.adapt_prototype.PrototypeFlowPlanner", side_effect=lambda _config: PrototypeTrainModel()), \
                 patch("scripts.adapt_prototype.invert_pair", side_effect=invert), \
                 patch("scripts.adapt_prototype.record_source_snapshot", return_value="test"):
                adapt_main()

            self.assertEqual(len(inverted), 86)
            self.assertTrue(all(call[0].training is False for call in inverted))
            self.assertTrue(all(call[0].bank.centers.requires_grad is False for call in inverted))
            self.assertTrue(inverted[0][1][2].all())
            self.assertTrue(torch.equal(inverted[0][2][2], torch.arange(80)[None] < 61))
            self.assertEqual({key: value for key, value in inverted[0][3].items() if key != "generator"},
                             {"steps": 20, "lr": .05, "regularization": .01,
                              "temperature": 1., "chunk_size": 4})
            self.assertIsInstance(inverted[0][3]["generator"], torch.Generator)
            adapted = torch.load(output / "adapted.pt", map_location="cpu")
            run = json.loads((output / "run.json").read_text())
            torch.testing.assert_close(adapted["model"]["bank.centers"], selected["bank.centers"])
            self.assertEqual(adapted["pair_ids"], [f"pair_{i:03d}" for i in range(86)])
            self.assertEqual(run["prototype_center_updates"], 7)
            self.assertEqual(run["pairs_inverted"], 86)


if __name__ == "__main__":
    unittest.main()
