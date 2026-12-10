"""Learnable ego noise templates with a frozen, pretrained DP sampler."""

import torch
from torch import nn

from models.diffusion.planner import Diffusion_Planner


class DPPrototypePlanner(Diffusion_Planner):
    def __init__(self, config):
        if config.diffusion_model_type != "x_start":
            raise ValueError("DP prototypes require the original x_start predictor")
        super().__init__(config)
        count = config.prototype_count
        if type(count) is not int or count < 1:
            raise ValueError("prototype_count must be positive")
        self.noise_templates = nn.Parameter(torch.randn(count, config.future_len, 4) * 0.5)
        self.router = nn.Linear(2 * config.hidden_dim + 4, count)
        self.predicted_neighbor_num = config.predicted_neighbor_num

    def scene_features(self, inputs):
        encoded = self.encoder(inputs)["encoding"]
        route = self.decoder.decoder.dit.route_encoder(inputs["route_lanes"])
        return torch.cat((encoded.mean(dim=1), route, inputs["ego_current_state"][:, :4]), dim=-1)

    def template_predictions(self, inputs, template_ids, neighbor_noise, with_grad=False):
        if template_ids.ndim != 1:
            raise ValueError("template_ids must be a vector")
        batch = len(template_ids)
        expected = (batch, self.predicted_neighbor_num, self.noise_templates.shape[1], 4)
        if neighbor_noise.shape != expected:
            raise ValueError(f"Neighbor noise must have shape {expected}")
        noise = torch.cat((self.noise_templates[template_ids, None], neighbor_noise), dim=1)
        return self.sample(inputs, noise, with_grad=with_grad)

    def forward(self, inputs):
        if self.training:
            raise RuntimeError("Frozen DP prototypes must stay in eval mode")
        probabilities = self.router(self.scene_features(inputs)).softmax(dim=-1)
        ids = probabilities.argmax(dim=-1)
        neighbors = torch.randn(
            (len(ids), self.predicted_neighbor_num, self.noise_templates.shape[1], 4),
            device=self.noise_templates.device, dtype=self.noise_templates.dtype,
        ) * 0.5
        prediction = self.template_predictions(inputs, ids, neighbors)
        return {}, {"prediction": prediction, "prototype_ids": ids, "weights": probabilities}
