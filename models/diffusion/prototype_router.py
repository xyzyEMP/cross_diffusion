from __future__ import annotations

import torch
from torch import nn


class PrototypeRouter(nn.Module):
    def __init__(self, feature_dim, K, d):
        super().__init__()
        if feature_dim < 1 or K < 1 or d < 1:
            raise ValueError("feature_dim, K, and d must be positive")
        self.feature_dim, self.K, self.d = feature_dim, K, d
        self.prior = nn.Linear(feature_dim, K)
        self.log_metric = nn.Parameter(torch.zeros(feature_dim))

    def _prior(self, features):
        return self.prior(features).softmax(dim=-1)

    def _memory(self, features, memory, sample_offsets):
        prior = self._prior(features)
        if memory is None:
            shape = (len(features), self.K, self.d)
            offsets = features.new_zeros(shape)
            return prior, torch.randn_like(offsets) if sample_offsets else offsets
        required = {"scene_features", "prototype_weights", "latent_offsets"}
        if not required.issubset(memory):
            raise ValueError(f"memory is missing keys: {sorted(required - memory.keys())}")
        scenes, labels, offsets = (memory[key] for key in ("scene_features", "prototype_weights", "latent_offsets"))
        if (scenes.ndim != 2 or tuple(scenes.shape[1:]) != (self.feature_dim,)
                or labels.shape != (len(scenes), self.K) or offsets.shape != (len(scenes), self.K, self.d)
                or len(scenes) == 0):
            raise ValueError("memory tensors have incompatible shapes")
        if not all(torch.isfinite(t).all() for t in (scenes, labels, offsets)) or (labels < 0).any():
            raise ValueError("memory tensors must be finite and prototype_weights nonnegative")
        if not torch.allclose(labels.sum(dim=-1), torch.ones(len(labels), device=labels.device, dtype=labels.dtype), atol=1e-4, rtol=1e-4):
            raise ValueError("memory prototype_weights must be probability distributions")
        row_weights = memory.get("row_weights")
        if row_weights is None:
            row_weights = scenes.new_ones(len(scenes))
        if row_weights.shape != (len(scenes),) or not torch.isfinite(row_weights).all() or (row_weights <= 0).any():
            raise ValueError("row_weights must be finite positive values with shape [M]")

        metric = self.log_metric.exp().to(device=features.device, dtype=features.dtype)
        distance = ((features[:, None] - scenes.to(features)).square() * metric).mean(dim=-1)
        attention = (row_weights.to(features).log()[None] - distance).softmax(dim=1)
        mass = attention[:, :, None] * labels.to(features)[None, :, :]
        retrieval = mass.sum(dim=1)
        confidence = (-distance.min(dim=1).values).exp()[:, None]
        weights = confidence * retrieval + (1 - confidence) * prior
        tiny = torch.finfo(features.dtype).tiny
        retrieved = torch.einsum("bmk,mkd->bkd", mass, offsets.to(features))
        retrieved = retrieved / retrieval.clamp_min(tiny)[..., None]
        memory_fraction = confidence * retrieval / weights.clamp_min(tiny)
        if sample_offsets:
            use_memory = torch.rand_like(weights) < memory_fraction
            return weights, torch.where(use_memory[..., None], retrieved, torch.randn_like(retrieved))
        return weights, memory_fraction[..., None] * retrieved

    def forward(self, features, memory=None, *, sample_offsets=False):
        if (not isinstance(features, torch.Tensor) or features.ndim != 2
                or features.shape[1] != self.feature_dim or not torch.isfinite(features).all()):
            raise ValueError(f"features must be finite [B,{self.feature_dim}]")
        return self._memory(features, memory, sample_offsets)

    def episodic_loss(self, support_features, support_weights, query_features, query_weights):
        if (support_features.ndim != 2 or query_features.ndim != 2
                or support_features.shape[1] != self.feature_dim or query_features.shape[1] != self.feature_dim
                or support_weights.shape != (len(support_features), self.K)
                or query_weights.shape != (len(query_features), self.K)
                or len(support_features) == 0 or len(query_features) == 0):
            raise ValueError("episodic support/query tensors have incompatible shapes")
        if not all(torch.isfinite(x).all() for x in (support_features, support_weights, query_features, query_weights)):
            raise ValueError("episodic tensors must be finite")
        if (support_weights < 0).any() or (query_weights < 0).any():
            raise ValueError("prototype targets must be nonnegative")
        for name, weights in (("support", support_weights), ("query", query_weights)):
            if not torch.allclose(weights.sum(dim=-1), torch.ones(len(weights), device=weights.device, dtype=weights.dtype), atol=1e-4, rtol=1e-4):
                raise ValueError(f"{name} prototype targets must be probability distributions")
        predictions, _ = self(query_features, {
            "scene_features": support_features,
            "prototype_weights": support_weights,
            "latent_offsets": support_features.new_zeros((len(support_features), self.K, self.d)),
        })
        prior = self._prior(query_features)
        prior_loss = -(query_weights * prior.clamp_min(1e-12).log()).sum(dim=-1).mean()
        posterior_loss = -(query_weights * predictions.clamp_min(1e-12).log()).sum(dim=-1).mean()
        return prior_loss + posterior_loss
