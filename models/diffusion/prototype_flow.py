from __future__ import annotations

import torch
import torch.nn as nn

from models.diffusion.planner import Diffusion_Planner
from models.diffusion.prototype_router import PrototypeRouter


class PrototypeBank(nn.Module):
    def __init__(self, count: int, dim: int, future_len: int, sigma: float):
        super().__init__()
        if (any(not isinstance(value, int) or value < 1 for value in (count, dim, future_len))
                or not torch.isfinite(torch.tensor(sigma)) or sigma <= 0):
            raise ValueError("prototype count, dimension, future length, and sigma must be positive")
        self.centers = nn.Parameter(torch.randn(count, dim))
        self.projection = nn.Linear(dim, future_len * 4, bias=False)
        self.future_len = future_len
        self.sigma = sigma

    def forward(self, k: torch.Tensor, u: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
        latent = self.centers[k] + u
        return self.projection(latent).reshape(*latent.shape[:-1], self.future_len, 4) + self.sigma * epsilon


class PrototypeFlowPlanner(Diffusion_Planner):
    """Prototype-start conditional flow using the pretrained DP encoder and DiT."""

    def __init__(self, config):
        if config.diffusion_model_type != "velocity":
            raise ValueError("Prototype flow requires diffusion_model_type='velocity'")
        super().__init__(config)
        count = getattr(config, "prototype_count", 32)
        dim = getattr(config, "prototype_dim", 16)
        self.flow_steps = getattr(config, "flow_steps", 10)
        self.prototype_sigma = getattr(config, "prototype_sigma", 0.1)
        if not isinstance(self.flow_steps, int) or self.flow_steps < 1:
            raise ValueError("flow_steps must be a positive integer")
        self.bank = PrototypeBank(count, dim, config.future_len, self.prototype_sigma)
        self.router = PrototypeRouter(2 * config.hidden_dim + 4, count, dim)
        self.memory = None

    def condition(self, inputs):
        encoded = self.encoder(inputs)["encoding"]
        decoder = self.decoder.decoder
        route = decoder.dit.route_encoder(inputs["route_lanes"])
        ego = inputs["ego_current_state"][:, None, :4]
        neighbors = inputs["neighbor_agents_past"][:, :decoder._predicted_neighbor_num, -1, :4]
        return encoded, route, torch.cat((ego, neighbors), dim=1)

    def features(self, condition):
        encoded, route, current = condition
        return torch.cat([encoded.mean(dim=1), route, current[:, 0]], dim=-1)

    def normalize_target(self, x):
        mean = self.decoder.decoder._state_normalizer.mean.reshape(-1, 4)[0].to(x)
        std = self.decoder.decoder._state_normalizer.std.reshape(-1, 4)[0].to(x)
        return (x - mean) / std

    def denormalize_target(self, x):
        mean = self.decoder.decoder._state_normalizer.mean.reshape(-1, 4)[0].to(x)
        std = self.decoder.decoder._state_normalizer.std.reshape(-1, 4)[0].to(x)
        return x * std + mean

    def _velocity(self, condition, x, t):
        encoded, route, current = condition
        # Only ego has a supervised future. Neighbors retain their observed current tokens.
        neighbor_future = x.new_zeros((len(x), current.size(1) - 1, *x.shape[1:]))
        future = torch.cat((x[:, None], neighbor_future), dim=1)
        inp = torch.cat((current[:, :, None], future), dim=2).flatten(2)
        output = self.decoder.decoder.dit(
            inp, t, encoded, None, (current[:, 1:] == 0).all(-1), route_encoding=route,
        )
        output = output[:, 0].reshape(len(x), self.bank.future_len + 1, 4)[:, 1:]
        if not torch.isfinite(output).all():
            raise ValueError("DiT velocity output must be finite")
        return output

    def generate(self, condition, z):
        if z.ndim != 3 or z.shape[1:] != (self.bank.future_len, 4):
            raise ValueError(f"z must have shape [B, {self.bank.future_len}, 4]")
        if len(z) == 0 or not torch.isfinite(z).all():
            raise ValueError("z must be nonempty and finite")
        x = z
        steps = self.flow_steps
        for i in range(steps):
            t = torch.full((len(x),), i / steps, device=x.device, dtype=x.dtype)
            velocity = self._velocity(condition, x, t)
            x = x + velocity / steps
        if not torch.isfinite(x).all():
            raise ValueError("flow output must be finite")
        return self.denormalize_target(x)

    def source_losses(self, inputs, y, mask):
        if (y.ndim != 3 or y.shape[1:] != (self.bank.future_len, 4)
                or mask.shape != y.shape[:2] or mask.dtype != torch.bool
                or len(y) == 0 or not mask.any(dim=-1).all()):
            raise ValueError("y and boolean mask must have shapes [B,T,4] and [B,T] with valid frames per sample")
        if not torch.isfinite(y).all():
            raise ValueError("y must be finite")
        condition = self.condition(inputs)
        target = self.normalize_target(y)
        batch, steps, _ = target.shape
        k_ids = torch.arange(self.bank.centers.shape[0], device=y.device)
        eps_bank = torch.zeros((len(k_ids), steps, 4), device=y.device, dtype=y.dtype)
        bases = self.bank(k_ids, torch.zeros_like(self.bank.centers), eps_bank)
        distance = ((bases[None] - target[:, None]).square().sum(-1) * mask[:, None]).sum(-1)
        distance = distance / mask.sum(-1, keepdim=True).clamp_min(1)
        weights = torch.softmax(-distance, dim=-1).detach()
        fitted = (weights * distance).sum(-1)

        features = self.features(condition)
        k = torch.multinomial(weights, 1).squeeze(-1)
        u = torch.randn((batch, self.bank.centers.shape[-1]), device=y.device, dtype=y.dtype)
        epsilon = torch.randn_like(target)
        z = self.bank(k, u, epsilon)
        t = torch.rand(batch, device=y.device, dtype=y.dtype)
        xt = (1 - t[:, None, None]) * z + t[:, None, None] * target
        xt = torch.where(mask[:, :, None], xt, z)
        pred = self._velocity(condition, xt, t)
        target_velocity = target - z
        fm = (((pred - target_velocity).square().sum(-1)) * mask).sum(-1) / mask.sum(-1)
        return (fm + fitted).mean(), features, weights

    def _candidates(self, condition, count):
        features = self.features(condition)
        weights, offsets = self.router(features, self.memory, sample_offsets=True)
        if count < 1:
            raise ValueError("candidate count must be positive")
        count = min(count, weights.shape[-1])
        ids = weights.topk(count, dim=-1).indices
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        u = offsets[batch, ids]
        epsilon = torch.randn((*ids.shape, self.bank.future_len, 4), device=features.device, dtype=features.dtype)
        starts = self.bank(ids, u, epsilon)
        trajectories = self.generate(
            tuple(value.repeat_interleave(count, 0) for value in condition),
            starts.flatten(0, 1),
        ).reshape(len(ids), count, self.bank.future_len, 4)
        return trajectories, weights.gather(1, ids), ids

    def candidates(self, inputs, count=4):
        return self._candidates(self.condition(inputs), count)

    def forward(self, inputs):
        condition = self.condition(inputs)
        trajectories, weights, ids = self._candidates(condition, 4)
        return {"encoding": condition[0]}, {
            "prediction": trajectories[:, :1],
            "candidates": trajectories,
            "weights": weights,
            "prototype_ids": ids,
        }

    def sample(self, inputs, initial_noise=None, with_grad=False):
        if self.training:
            raise RuntimeError("Call eval() before sampling")
        if initial_noise is not None:
            raise ValueError("initial_noise is unsupported; PrototypeFlowPlanner samples its prototype start")
        with torch.set_grad_enabled(with_grad):
            trajectories, _, _ = self.candidates(inputs, count=1)
            return trajectories[:, 0:1]
