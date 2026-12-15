"""Learnable ego prototypes using the pretrained DP sampler."""

import math
import torch
from torch import nn

from datasets.head_tartan_transfer import corridor_points
from datasets.transforms.trajectory_shape import P8_FORMAT, SHAPE_FORMAT
from models.diffusion.planner import Diffusion_Planner


def _shape_basis(points, rank, centers):
    phase = torch.arange(1, points + 1, device=centers.device, dtype=centers.dtype) / points
    return torch.stack([math.comb(rank, j) * phase.pow(j) * (1 - phase).pow(rank - j)
                        for j in range(1, rank + 1)], dim=-1)


class DPPrototypePlanner(Diffusion_Planner):
    def __init__(self, config):
        if config.diffusion_model_type != "x_start":
            raise ValueError("DP prototypes require the original x_start predictor")
        super().__init__(config)
        count = config.prototype_count
        if type(count) is not int or count < 1:
            raise ValueError("prototype_count must be positive")
        self.prototype_mode = getattr(config, "prototype_mode", "noise")
        if self.prototype_mode not in ("noise", "deformable", "paired_shape"):
            raise ValueError(f"Unknown prototype mode: {self.prototype_mode}")
        self.future_len = config.future_len
        initial_templates = torch.randn(count, self.future_len, 4) * 0.5
        self.noise_templates = nn.Parameter(initial_templates)
        self.router = nn.Linear(2 * config.hidden_dim + 4, count)
        self.geometry_router = None
        self.predicted_neighbor_num = config.predicted_neighbor_num
        if self.prototype_mode == "deformable":
            if getattr(config, "dp_sampling_mode", "legacy") != "direct":
                raise ValueError("Deformable prototypes require direct one-step sampling")
            size, rank = config.prototype_basis_size, config.deformation_rank
            if (type(size) is not int or not 1 <= size < self.future_len
                    or type(rank) is not int or not 1 <= rank <= 2 * size):
                raise ValueError("Require 1 <= basis size < future length and 1 <= rank <= 2 * basis size")
            # Preserve the common router and subsequent RNG stream across the two experiments.
            with torch.random.fork_rng(devices=[]):
                self.noise_templates = nn.Parameter(initial_templates[:, :size, :2].clone() * 0.1)
                self.deformation_basis = nn.Parameter(torch.randn(count, rank, size, 2) * 0.05)
                phase = torch.arange(1, self.future_len + 1, dtype=torch.float32) / self.future_len
                frequency = torch.arange(1, size + 1, dtype=torch.float32)
                self.register_buffer("phase", phase)
                self.register_buffer("smooth_basis", torch.sin(math.pi * phase[:, None] * frequency) / frequency)
                self.parameter_head = nn.Linear(self.future_len * 4, rank + 2)
                nn.init.normal_(self.parameter_head.weight, std=0.001)
                nn.init.zeros_(self.parameter_head.bias)
                with torch.no_grad():
                    self.parameter_head.bias[1] = math.log(8.)
        elif self.prototype_mode == "paired_shape":
            if getattr(config, "dp_sampling_mode", "legacy") != "direct":
                raise ValueError("Shape prototypes require direct one-step sampling")
            centers = torch.as_tensor(config.prototype_shape_centers, dtype=torch.float32)
            if (count < 2 or centers.shape != (count, self.future_len, 2)
                    or not torch.isfinite(centers).all()):
                raise ValueError("Shape centers must be finite [prototype_count, future_len, 2]")
            heading = torch.zeros_like(centers)
            heading[..., 0] = 1.
            self.noise_templates = nn.Parameter(torch.cat((centers, heading), -1), requires_grad=False)
            distances = (centers[:, None] - centers[None]).square().mean(dim=(-1, -2))
            off_diagonal = ~torch.eye(count, dtype=torch.bool)
            if not (distances[off_diagonal] > 0).all():
                raise ValueError("Shape prototype centers must be distinct")
            self.register_buffer("prototype_distances", distances / distances[off_diagonal].mean())
            self.domain_adapters = nn.ModuleDict({
                domain: nn.Linear(self.future_len * 4, self.future_len + 1)
                for domain in ("car", "dog")
            })
            for head in self.domain_adapters.values():
                nn.init.normal_(head.weight, std=0.001)
                nn.init.zeros_(head.bias)
                with torch.no_grad():
                    head.bias[0] = math.log(8.)
            self.prototype_domain = "dog"
            self.shape_format = getattr(config, "prototype_shape_format", SHAPE_FORMAT)
            self.observation_normalizer = config.observation_normalizer
            self.goal_weight = getattr(config, "prototype_goal_weight", None)
            if self.goal_weight is not None and (self.shape_format != P8_FORMAT
                                                 or not math.isfinite(self.goal_weight) or self.goal_weight <= 0):
                raise ValueError("Goal scoring requires P/8 centers and a positive finite weight")
            self.shape_variant = getattr(config, "prototype_shape_variant", "baseline")
            if self.shape_variant not in ("baseline", "sinkhorn", "bounded_residual",
                                          "invariant_distillation", "semantic_preservation"):
                raise ValueError(f"Unknown shape variant: {self.shape_variant}")
            if self.shape_variant == "sinkhorn":
                self.sinkhorn_epsilon = config.prototype_sinkhorn_epsilon
                self.sinkhorn_iterations = config.prototype_sinkhorn_iterations
                self.sinkhorn_tolerance = config.prototype_sinkhorn_tolerance
                if (not math.isfinite(self.sinkhorn_epsilon) or self.sinkhorn_epsilon <= 0
                        or type(self.sinkhorn_iterations) is not int or self.sinkhorn_iterations < 1
                        or not math.isfinite(self.sinkhorn_tolerance) or self.sinkhorn_tolerance <= 0):
                    raise ValueError("Sinkhorn epsilon, iterations and tolerance must be positive")
            if self.shape_variant in ("bounded_residual", "semantic_preservation"):
                rank = config.prototype_residual_rank
                bound = config.prototype_residual_bound
                self.residual_smoothness_weight = config.prototype_residual_smoothness_weight
                if (type(rank) is not int or rank < 1 or not math.isfinite(bound) or bound <= 0
                        or not math.isfinite(self.residual_smoothness_weight)
                        or self.residual_smoothness_weight < 0):
                    raise ValueError("Invalid shape residual rank, bound or smoothness weight")
                self.register_buffer("shape_residual_basis", _shape_basis(self.future_len, rank, centers))
                path = torch.cat((centers.new_zeros(count, 1, 2), centers), dim=1)
                lengths = (path[:, 1:] - path[:, :-1]).norm(dim=-1).sum(-1)
                self.register_buffer("shape_residual_limit", lengths * bound)
                # Keep the common initialization and subsequent sampling stream unchanged.
                with torch.random.fork_rng(devices=[]):
                    self.domain_residual_heads = nn.ModuleDict({
                        domain: nn.Linear(self.future_len * 4, rank * 2) for domain in ("car", "dog")
                    })
                    for head in self.domain_residual_heads.values():
                        nn.init.zeros_(head.weight)
                        nn.init.zeros_(head.bias)
                if self.shape_variant == "semantic_preservation":
                    self.semantic_margin_fraction = config.prototype_semantic_margin_fraction
                    self.semantic_weight = config.prototype_semantic_weight
                    if (not 0 < self.semantic_margin_fraction <= 0.5
                            or not math.isfinite(self.semantic_weight) or self.semantic_weight <= 0):
                        raise ValueError("Semantic margin fraction must be in (0, .5] and weight positive")
                    separation = distances.masked_fill(~off_diagonal, float("inf")).min(-1).values
                    self.register_buffer("prototype_separation_squared", separation)
            if self.shape_variant == "invariant_distillation":
                width = config.prototype_invariance_hidden_dim
                self.invariance_weight = config.prototype_invariance_weight
                self.invariance_views = config.prototype_invariance_views
                if (type(width) is not int or width < 1 or not math.isfinite(self.invariance_weight)
                        or self.invariance_weight <= 0 or len(self.invariance_views) < 2
                        or any(len(view) != 2 or any(not math.isfinite(v) or v <= 0 for v in view)
                               for view in self.invariance_views)):
                    raise ValueError("Invalid shape invariance width, weight or scale/time views")
                with torch.random.fork_rng(devices=[]):
                    self.trajectory_shape_encoder = nn.Sequential(
                        nn.Linear(self.future_len * 2, width), nn.SiLU(), nn.Linear(width, count))

            self.shape_adaptation = None
            if getattr(config, "prototype_adaptation", None):
                self.enable_shape_adaptation(config.prototype_adaptation,
                                             router_variant=getattr(config, "prototype_router_variant", None))

    def enable_shape_adaptation(self, mode, *, router_variant=None):
        if (mode not in ("b1", "b2", "b3", "b4") or self.shape_format != P8_FORMAT
                or self.shape_variant != "baseline" or self.shape_adaptation is not None):
            raise ValueError("Shape adaptation requires the original P/8 planner")
        if router_variant is not None and (router_variant != "r1" or mode != "b1" or self.goal_weight is None):
            raise ValueError("R1 requires B1 with Goal scoring")
        self.shape_adaptation = mode
        base = self.noise_templates.detach()[..., :2]
        self.register_buffer("shape_anchors", base.clone())
        self.register_buffer("control_basis", _shape_basis(self.future_len, 4, base))
        self.shape_controls = nn.Parameter(base.new_zeros(len(base), 4, 2))
        if router_variant == "r1":
            with torch.random.fork_rng(devices=[]):
                self.geometry_router = nn.Linear(self.router.in_features, self.control_basis.shape[1]).to(base)
            nn.init.zeros_(self.geometry_router.weight)
            nn.init.zeros_(self.geometry_router.bias)

    def shape_xy(self):
        if self.shape_adaptation is None:
            return self.noise_templates[..., :2]
        return self.shape_anchors + self.control_basis @ self.shape_controls

    def template_states(self, template_ids):
        if self.prototype_mode == "paired_shape" and self.shape_adaptation:
            return torch.cat((self.shape_xy()[template_ids], self.noise_templates[template_ids, :, 2:]), -1)
        if self.prototype_mode in ("noise", "paired_shape"):
            return self.noise_templates[template_ids]
        xy = torch.einsum("tm,bmc->btc", self.smooth_basis, self.noise_templates[template_ids])
        straight = torch.stack((self.phase, torch.zeros_like(self.phase)), dim=-1)
        heading = torch.zeros_like(xy)
        heading[..., 0] = 1.
        return torch.cat((xy + straight, heading), dim=-1)

    def scene_features(self, inputs):
        encoded = self.encoder(inputs)["encoding"]
        route = self.decoder.decoder.dit.route_encoder(inputs["route_lanes"])
        return torch.cat((encoded.mean(dim=1), route, inputs["ego_current_state"][:, :4]), dim=-1)

    def router_logits(self, inputs, *, use_goal):
        features = self.scene_features(inputs)
        logits = self.router(features)
        if self.geometry_router is None and (not use_goal or self.goal_weight is None):
            return logits
        raw = self.observation_normalizer.inverse({"route_lanes": inputs["route_lanes"]})
        samples = self.future_len if self.geometry_router is not None else 1
        route = corridor_points(raw["route_lanes"], samples)
        paths = 8. * self.shape_xy()
        if use_goal:
            logits = logits - self.goal_weight * (paths[:, -1] - route[:, -1, None]).square().sum(-1)
        if self.geometry_router is not None:
            weights = self.geometry_router(features) @ self.control_basis.T
            error = (paths.detach()[None] - route[:, None]).square().sum(-1)
            logits = logits - (weights[:, None] * error).mean(-1)
        return logits

    def template_predictions(self, inputs, template_ids, neighbor_noise, with_grad=False, *, domain=None,
                             return_shape_details=False):
        if template_ids.ndim != 1:
            raise ValueError("template_ids must be a vector")
        batch = len(template_ids)
        expected = (batch, self.predicted_neighbor_num, self.future_len, 4)
        if neighbor_noise.shape != expected:
            raise ValueError(f"Neighbor noise must have shape {expected}")
        if return_shape_details and self.prototype_mode != "paired_shape":
            raise ValueError("Shape details require paired_shape")
        with torch.set_grad_enabled(with_grad):
            templates = self.template_states(template_ids)
            noise = torch.cat((templates[:, None], neighbor_noise), dim=1)
            prediction = self.sample(inputs, noise, with_grad=with_grad)
            if self.prototype_mode == "noise":
                return prediction
            normalized = self.decoder.decoder._state_normalizer(prediction)[:, 0]
            if self.prototype_mode == "paired_shape":
                domain = self.prototype_domain if domain is None else domain
                if domain not in self.domain_adapters:
                    raise ValueError(f"Unknown prototype domain: {domain}")
                parameters = self.domain_adapters[domain](normalized.flatten(1))
                scale = parameters[:, 0].exp()
                progress = parameters[:, 1:].softmax(-1).cumsum(-1)
                progress = progress / progress[:, -1:]
                shape = templates[..., :2]
                shape_details = {}
                if self.shape_variant in ("bounded_residual", "semantic_preservation"):
                    controls = self.domain_residual_heads[domain](normalized.flatten(1)).reshape(batch, -1, 2)
                    controls = (controls.tanh() * self.shape_residual_limit[template_ids, None, None]
                                / math.sqrt(2.))
                    shape = shape + torch.einsum("tr,brc->btc", self.shape_residual_basis, controls)
                    shape_details = {"shape_path": shape, "residual_controls": controls}
                # Apply the existing time map and scale to the canonical path.
                positions = progress * self.future_len
                lower = positions.floor().long().clamp(0, self.future_len - 1)
                fraction = (positions - lower).unsqueeze(-1)
                path = torch.cat((templates.new_zeros(batch, 1, 2), shape), dim=1)
                first = path.gather(1, lower[..., None].expand(-1, -1, 2))
                second = path.gather(1, (lower + 1)[..., None].expand(-1, -1, 2))
                xy = scale[:, None, None] * (first + fraction * (second - first))
                ego = torch.cat((xy, prediction[:, 0, :, 2:]), dim=-1)
                result = torch.cat((ego[:, None], prediction[:, 1:]), dim=1)
                return (result, shape_details) if return_shape_details else result
            parameters = self.parameter_head(normalized.flatten(1))
            angle, scale = parameters[:, 0], parameters[:, 1].exp()
            basis = torch.einsum("tm,brmc->btrc", self.smooth_basis, self.deformation_basis[template_ids])
            xy = templates[..., :2] + torch.einsum("btrc,br->btc", basis, parameters[:, 2:])
            cosine, sine = angle.cos()[:, None], angle.sin()[:, None]
            rotated = torch.stack((cosine * xy[..., 0] - sine * xy[..., 1],
                                   sine * xy[..., 0] + cosine * xy[..., 1]), dim=-1)
            ego = torch.cat((scale[:, None, None] * rotated, prediction[:, 0, :, 2:]), dim=-1)
            return torch.cat((ego[:, None], prediction[:, 1:]), dim=1)

    def forward(self, inputs):
        if self.training:
            raise RuntimeError("Frozen DP prototypes must stay in eval mode")
        use_goal = self.prototype_mode == "paired_shape" and self.prototype_domain == "dog"
        probabilities = self.router_logits(inputs, use_goal=use_goal).softmax(dim=-1)
        ids = probabilities.argmax(dim=-1)
        neighbors = torch.randn(
            (len(ids), self.predicted_neighbor_num, self.future_len, 4),
            device=self.noise_templates.device, dtype=self.noise_templates.dtype,
        ) * 0.5
        prediction = self.template_predictions(inputs, ids, neighbors)
        return {}, {"prediction": prediction, "prototype_ids": ids, "weights": probabilities}
