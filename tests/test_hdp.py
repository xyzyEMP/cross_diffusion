import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utils.config import Config
from models.diffusion.planner import Diffusion_Planner
from engine.hdp_loss import detached_integral, hdp_loss, trajectory_increments
from engine.training_utils import initialize_hdp_from_dp


class HDPTests(unittest.TestCase):
    def test_increment_integral_roundtrip_and_heading(self):
        traj = torch.randn(2, 12, 4)
        inc = trajectory_increments(traj)
        restored = detached_integral(inc[..., :2], 10)
        torch.testing.assert_close(restored, traj[..., :2])
        torch.testing.assert_close(inc[..., 2:], traj[..., 2:])

    def test_official_integral_forward_and_gradient(self):
        inc = torch.randn(1, 12, 2, requires_grad=True)
        out = detached_integral(inc, 10)
        torch.testing.assert_close(out, inc.cumsum(dim=1))
        out.sum().backward()
        # Upstream slices the channel axis, so the 10-step window does not detach XY gradients.
        torch.testing.assert_close(inc.grad, torch.arange(12, 0, -1).view(1, 12, 1).expand(-1, -1, 2).float())

    def _config(self, planner="hdp"):
        raw = json.loads(Path("checkpoints/args.json").read_text())
        raw.update(hidden_dim=12, num_heads=3, encoder_depth=1, decoder_depth=1,
                   future_len=12, device="cpu", planner=planner)
        raw["state_normalizer"] = {"mean": [0, 0, 0, 0], "std": [0.5, 0.5, 1, 1]}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "args.json"
            path.write_text(json.dumps(raw))
            return Config(str(path), guidance_fn=None)

    def test_planner_eval_shapes_and_sampling_geometry(self):
        config = self._config()
        model = Diffusion_Planner(config).eval()
        inputs = self._inputs()
        captured = {}

        def sampler(denoiser, noise, **kwargs):
            self.assertEqual(denoiser.model_type, "x_start")
            captured["shape"] = tuple(noise.shape)
            captured["noise"] = noise.detach().clone()
            captured.update(kwargs)
            return torch.ones_like(noise)

        with patch("models.diffusion.hdp_decoder.dpm_sampler", sampler):
            with torch.no_grad():
                _, outputs = model(inputs)
        pred = outputs["prediction"]
        self.assertEqual(tuple(pred.shape), (2, 1, 12, 4))
        self.assertEqual(captured["shape"], (2, 12, 4))
        torch.testing.assert_close(pred[0, 0, :, 0], torch.arange(1, 13) * .5)
        torch.testing.assert_close(pred[0, 0, :, 1], torch.arange(1, 13) * .5)
        torch.testing.assert_close(pred[..., 2:], torch.ones_like(pred[..., 2:]))
        self.assertEqual(tuple(captured["other_model_params"]["ego_current_states"].shape), (2, 2))
        inputs.update(sampled_trajectories=torch.randn(2, 12, 4), diffusion_time=torch.ones(2))
        with torch.no_grad():
            _, outputs = model(inputs)
        self.assertEqual(tuple(outputs["score"].shape), (2, 12, 4))
        self.assertTrue(outputs["score"].isfinite().all())

    @staticmethod
    def _inputs():
        return {
            "ego_current_state": torch.zeros(2, 10),
            "neighbor_agents_past": torch.zeros(2, 32, 21, 11),
            "route_lanes": torch.ones(2, 25, 20, 12),
            "lanes": torch.ones(2, 70, 20, 12),
            "lanes_speed_limit": torch.zeros(2, 70, 1),
            "lanes_has_speed_limit": torch.zeros(2, 70, 1, dtype=torch.bool),
            "static_objects": torch.zeros(2, 5, 10),
        }

    def test_dp_checkpoint_transfer_and_strict_source_load(self):
        dp_config = self._config("dp")
        hdp_config = self._config("hdp")
        source = Diffusion_Planner(dp_config)
        target = Diffusion_Planner(hdp_config)
        target_initial = {k: v.detach().clone() for k, v in target.state_dict().items()}
        source_state = {"module." + k: v.detach().clone() for k, v in source.state_dict().items()}
        key = next(k for k in source.state_dict() if k.startswith("encoder.") and source.state_dict()[k].dtype.is_floating_point)
        source_state["module." + key].fill_(0.375)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "dp.pt"
            torch.save({"ema_state_dict": source_state}, ckpt)
            report = initialize_hdp_from_dp(target, source, ckpt)
        self.assertEqual(set(report), {"loaded", "reinitialized", "unused_source"})
        self.assertIn(key, report["loaded"])
        torch.testing.assert_close(target.state_dict()[key], torch.full_like(target.state_dict()[key], 0.375))
        for prefix in ("decoder.decoder.dit.route_encoder", "decoder.decoder.dit.t_embedder"):
            compatible = next(k for k in target.state_dict() if k.startswith(prefix) and k in source.state_dict() and source.state_dict()[k].shape == target.state_dict()[k].shape)
            self.assertIn(compatible, report["loaded"])
        # Same-name, incompatible shapes must remain initialized in HDP.
        incompatible = "decoder.decoder.dit.agent_embedding.weight"
        self.assertIn(incompatible, report["reinitialized"])
        torch.testing.assert_close(target.state_dict()[incompatible], target_initial[incompatible])
        broken = dict(source_state)
        broken["module.not_a_real_parameter"] = torch.tensor(1.)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bad.pt"
            torch.save({"ema_state_dict": broken}, ckpt)
            with self.assertRaises(RuntimeError):
                initialize_hdp_from_dp(target, source, ckpt)

    def test_hdp_loss_perfect_prediction_mask_and_gradient(self):
        class DummySDE:
            def marginal_prob(self, x, t):
                return torch.zeros_like(x), torch.ones_like(t).reshape(-1, 1, 1)

        class Stub(torch.nn.Module):
            def __init__(self, score):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.sde = DummySDE()
                self.score = score

            def forward(self, inputs):
                assert inputs["sampled_trajectories"].shape == self.score.shape
                return None, {"score": self.score + self.p}

        config = self._config()
        config.planning_hybrid_loss = 1.0
        y = torch.randn(2, 12, 4)
        score = config.state_normalizer(trajectory_increments(y))
        model = Stub(score)
        inputs = {}
        mask = torch.ones(2, 12)
        loss = hdp_loss(model, config, inputs, y, mask)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        model.score = score.clone()
        model.score[:, -2:] += 100
        mask[:, -2:] = 0
        masked = hdp_loss(model, config, inputs, y, mask)
        self.assertAlmostEqual(float(masked), 0.0, places=6)
        model.score = score + 1
        grad_loss = hdp_loss(model, config, inputs, y, mask)
        grad_loss.backward()
        self.assertTrue(torch.isfinite(model.p.grad).all())


if __name__ == "__main__":
    unittest.main()
