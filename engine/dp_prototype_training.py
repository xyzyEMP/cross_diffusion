"""Paired reconstruction and routing through the DP sampler."""

import math
import numpy as np
import torch

from datasets.transforms.trajectory_shape import canonicalize_trajectory, trajectory_time_views


SHAPE_AUXILIARY_METRICS = {
    "baseline": (),
    "sinkhorn": (),
    "bounded_residual": ("residual_smoothness",),
    "invariant_distillation": ("shape_teacher_ce", "shape_invariance", "shape_distillation"),
    "semantic_preservation": ("residual_smoothness", "prototype_semantic_margin"),
}


def sinkhorn_divergence(log_p, log_q, cost, *, epsilon=0.5, max_iterations=1000, tolerance=1e-5):
    """Debiased entropic OT with converged, fixed-cost envelope gradients."""
    if (log_p.ndim != 2 or log_q.shape != log_p.shape
            or cost.shape != (log_p.shape[-1], log_p.shape[-1]) or cost.requires_grad
            or not torch.isfinite(log_p).all() or not torch.isfinite(log_q).all()
            or not torch.isfinite(cost).all() or (cost < 0).any()
            or not torch.allclose(cost, cost.T)
            or not math.isfinite(epsilon) or epsilon <= 0
            or type(max_iterations) is not int or max_iterations < 1
            or not math.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("Sinkhorn requires log probabilities, fixed symmetric costs and positive solver settings")
    for probabilities in (log_p, log_q):
        if not torch.allclose(probabilities.logsumexp(-1), probabilities.new_zeros(len(probabilities)),
                              atol=1e-5, rtol=0.):
            raise ValueError("Sinkhorn inputs must be normalized log probabilities")
    # Solve cross/self problems together. Float64 duals avoid cancellation for peaked routers.
    left = torch.cat((log_p, log_p, log_q)).double().log_softmax(-1)
    right = torch.cat((log_q, log_p, log_q)).double().log_softmax(-1)
    matrix = cost.detach().double()
    with torch.no_grad():
        log_a, log_b = left.detach(), right.detach()
        a, b = log_a.exp(), log_b.exp()
        f = torch.zeros_like(log_a)
        g = torch.zeros_like(log_b)
        for iteration in range(max_iterations):
            f = epsilon * (log_a - ((g[:, None, :] - matrix) / epsilon).logsumexp(-1))
            g = epsilon * (log_b - ((f[:, :, None] - matrix) / epsilon).logsumexp(-2))
            if (iteration + 1) % 10 == 0 or iteration + 1 == max_iterations:
                transport = ((f[:, :, None] + g[:, None, :] - matrix) / epsilon).exp()
                error = torch.maximum((transport.sum(-1) - a).abs().max(),
                                      (transport.sum(-2) - b).abs().max())
                if not torch.isfinite(error):
                    raise ValueError("Non-finite Sinkhorn marginal error")
                if error <= tolerance:
                    break
        else:
            raise ValueError(f"Sinkhorn did not converge: marginal error={error.item():.6g}")
    # At the dual optimum the envelope theorem gives gradients f and g w.r.t. masses.
    values = ((left.exp() * f).sum(-1) + (right.exp() * g).sum(-1)
              - epsilon * transport.sum((-1, -2)))
    cross, self_p, self_q = values.chunk(3)
    result = cross - (self_p + self_q) / 2
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite Sinkhorn divergence")
    return result.to(log_p.dtype)


def combine_pair_errors(car_error, dog_error, reduction="mean"):
    if reduction == "mean":
        return (car_error + dog_error) / 2
    if reduction == "max":
        return torch.maximum(car_error, dog_error)
    raise ValueError(f"Unknown pair error reduction: {reduction}")


def template_errors(model, batch, ids, neighbor_noise, *, with_grad=False, domain=None):
    inputs, target, mask = batch
    if len(target) != 1 or not mask.any() or mask.shape != target.shape[:2]:
        raise ValueError("Template reconstruction requires one sample with valid future frames")
    repeated = {key: value.expand(len(ids), *value.shape[1:]).contiguous() for key, value in inputs.items()}
    neighbors = neighbor_noise.expand(len(ids), *neighbor_noise.shape[1:])
    options = {} if domain is None else {"domain": domain}
    prediction = model.template_predictions(repeated, ids, neighbors, with_grad=with_grad, **options)[:, 0]
    std = model.decoder.decoder._state_normalizer.std.reshape(-1, 4)[0].to(prediction)
    error = (((prediction - target) / std).square().sum(-1) * mask).sum(-1) / mask.sum()
    if not torch.isfinite(error).all():
        raise ValueError("Non-finite paired template reconstruction error")
    return error


def pair_errors(model, car, dog, noises, chunk_size):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    car_errors, dog_errors = [], []
    with torch.no_grad():
        for start in range(0, len(model.noise_templates), chunk_size):
            ids = torch.arange(start, min(start + chunk_size, len(model.noise_templates)),
                               device=model.noise_templates.device)
            car_errors.append(template_errors(model, car, ids, noises[0]))
            dog_errors.append(template_errors(model, dog, ids, noises[1]))
    return torch.cat(car_errors), torch.cat(dog_errors)


def backward_templates(model, car, dog, noises, posterior, chunk_size, pair_count, *, pair_error_reduction="mean"):
    for start in range(0, len(model.noise_templates), chunk_size):
        ids = torch.arange(start, min(start + chunk_size, len(model.noise_templates)),
                           device=model.noise_templates.device)
        car_error = template_errors(model, car, ids, noises[0], with_grad=True)
        dog_error = template_errors(model, dog, ids, noises[1], with_grad=True)
        joint_error = combine_pair_errors(car_error, dog_error, pair_error_reduction)
        loss = (posterior[ids] * joint_error).sum() / pair_count
        loss.backward()


def paired_router_loss(model, car, dog, posterior, *, train_features=False):
    with torch.set_grad_enabled(train_features and torch.is_grad_enabled()):
        car_features = model.scene_features(car[0])
        dog_features = model.scene_features(dog[0])
    car_log_probs = model.router(car_features).log_softmax(-1).squeeze(0)
    dog_log_probs = model.router(dog_features).log_softmax(-1).squeeze(0)
    loss = -(posterior * (car_log_probs + dog_log_probs) / 2).sum()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite paired routing loss")
    return loss, (car_log_probs.argmax() == dog_log_probs.argmax()).item()


class PairedTrainingLoss(torch.nn.Module):
    def __init__(self, model, stage, *, train_features=False, pair_error_reduction="mean",
                 router_loss_weight=1.):
        super().__init__()
        if stage not in ("templates", "router", "joint"):
            raise ValueError(f"Unknown paired training stage: {stage}")
        self.model = model
        self.stage = stage
        self.train_features = train_features
        self.pair_error_reduction = pair_error_reduction
        self.router_loss_weight = router_loss_weight

    def forward(self, car, dog, noises, posterior, ids=None, *, include_router=True):
        if self.stage == "router":
            return paired_router_loss(self.model, car, dog, posterior,
                                      train_features=self.train_features)
        if ids is None:
            ids = torch.arange(len(self.model.noise_templates), device=self.model.noise_templates.device)
        car_error = template_errors(self.model, car, ids, noises[0], with_grad=True)
        dog_error = template_errors(self.model, dog, ids, noises[1], with_grad=True)
        joint_error = combine_pair_errors(car_error, dog_error, self.pair_error_reduction)
        loss = (posterior[ids] * joint_error).sum()
        if self.stage == "joint" and include_router:
            router_loss, agreement = paired_router_loss(self.model, car, dog, posterior,
                                                        train_features=self.train_features)
            return loss + self.router_loss_weight * router_loss, {
                "router_loss": router_loss.detach(), "top1_agreement": agreement,
            }
        return loss, None


def _gt_shapes(model, target, mask):
    if (model.prototype_mode != "paired_shape" or target.ndim != 3
            or mask.shape != target.shape[:2] or mask.dtype != torch.bool):
        raise ValueError("Shape labels require paired_shape and valid [B,T] masks")
    xy = target[..., :2].detach().cpu().numpy()
    valid = mask.detach().cpu().numpy()
    shapes = np.stack([canonicalize_trajectory(row, row_mask, model.future_len, shape_format=model.shape_format)
                       for row, row_mask in zip(xy, valid)])
    return torch.as_tensor(shapes, device=target.device, dtype=model.noise_templates.dtype)


def shape_labels(model, target, mask):
    """Match GT geometry to the fixed source dictionary, independently of predictions."""
    shapes = _gt_shapes(model, target, mask)
    distances = (shapes[:, None] - model.noise_templates[None, :, :, :2]).square().mean((-1, -2))
    return distances.argmin(-1)


def _shape_sample_terms(model, batch, neighbor_noise, domain, *, use_goal=False, labels=None):
    inputs, target, mask = batch
    if labels is None:
        labels = shape_labels(model, target, mask)
    variant = getattr(model, "shape_variant", "baseline")
    shape_details = {}
    if variant in ("bounded_residual", "semantic_preservation"):
        prediction, shape_details = model.template_predictions(
            inputs, labels, neighbor_noise, with_grad=True, domain=domain, return_shape_details=True)
        prediction = prediction[:, 0]
    else:
        prediction = model.template_predictions(inputs, labels, neighbor_noise, with_grad=True,
                                                domain=domain)[:, 0]
    std = model.decoder.decoder._state_normalizer.std.reshape(-1, 4)[0].to(prediction)
    reconstruction = ((((prediction - target) / std).square().sum(-1) * mask).sum(-1)
                      / mask.sum(-1))
    logits = model.router_logits(inputs, use_goal=use_goal)
    classification = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    log_probabilities = logits.log_softmax(-1)
    auxiliary = torch.zeros_like(reconstruction)
    metrics = {}
    if variant in ("bounded_residual", "semantic_preservation"):
        controls = shape_details["residual_controls"]
        controls = torch.cat((controls.new_zeros(len(controls), 1, 2), controls), dim=1)
        if controls.shape[1] < 3:
            smoothness = controls.square().mean((-1, -2)) * 0
        else:
            smoothness = (controls[:, 2:] - 2 * controls[:, 1:-1] + controls[:, :-2]).square().mean((-1, -2))
        metrics["residual_smoothness"] = smoothness
        auxiliary = auxiliary + model.residual_smoothness_weight * smoothness
        if variant == "semantic_preservation":
            displacement = (shape_details["shape_path"] - model.noise_templates[labels, :, :2]).square().mean((-1, -2))
            relative = displacement / model.prototype_separation_squared[labels]
            semantic = (relative - model.semantic_margin_fraction ** 2).relu()
            metrics["prototype_semantic_margin"] = semantic
            auxiliary = auxiliary + model.semantic_weight * semantic
    elif variant == "invariant_distillation":
        views = trajectory_time_views(target[..., :2].detach(), mask, model.future_len,
                                      model.invariance_views)
        # A fixed isotropic unit conversion retains per-trajectory scale information.
        views = views / std[:2].mean()
        batch_size, view_count = views.shape[:2]
        view_logits = model.trajectory_shape_encoder(views.flatten(0, 1).flatten(1))
        teacher_ce = torch.nn.functional.cross_entropy(
            view_logits, labels[:, None].expand(-1, view_count).reshape(-1), reduction="none")
        teacher_ce = teacher_ce.reshape(batch_size, view_count).mean(-1)
        view_log = view_logits.reshape(batch_size, view_count, -1).log_softmax(-1)
        mean_log = view_log.logsumexp(1) - math.log(view_count)
        invariance = (view_log.exp() * (view_log - mean_log[:, None])).sum(-1).mean(-1)
        distillation = (mean_log.detach().exp() * (mean_log.detach() - log_probabilities)).sum(-1)
        metrics = {"shape_teacher_ce": teacher_ce, "shape_invariance": invariance,
                   "shape_distillation": distillation}
        auxiliary = model.invariance_weight * (teacher_ce + invariance + distillation)
    if not torch.isfinite(reconstruction).all() or not torch.isfinite(classification).all():
        raise ValueError("Non-finite shape prototype reconstruction or classification loss")
    if not torch.isfinite(auxiliary).all():
        raise ValueError("Non-finite shape auxiliary loss")
    return (reconstruction, classification, logits.softmax(-1), labels,
            log_probabilities, auxiliary, metrics)


class ShapeSourceTrainingLoss(torch.nn.Module):
    def __init__(self, model, router_loss_weight=1.):
        super().__init__()
        self.model = model
        self.router_loss_weight = router_loss_weight

    def forward(self, batch, neighbor_noise, *, labels=None):
        reconstruction, classification, probabilities, labels, _, auxiliary, metrics = _shape_sample_terms(
            self.model, batch, neighbor_noise, "car", use_goal=False, labels=labels)
        loss = reconstruction.mean() + self.router_loss_weight * classification.mean() + auxiliary.mean()
        info = {"reconstruction_loss": reconstruction.mean().detach(),
                "router_loss": classification.mean().detach(),
                "correct": (probabilities.argmax(-1) == labels).sum().detach()}
        if getattr(self.model, "shape_variant", "baseline") != "baseline":
            info.update({key: value.mean().detach() for key, value in metrics.items()})
            info["auxiliary_loss"] = auxiliary.mean().detach()
        return loss, info


def _candidate_errors(model, car, dog, noises):
    ids = torch.arange(len(model.noise_templates), device=model.noise_templates.device)
    grad = torch.is_grad_enabled()
    return (template_errors(model, car, ids, noises[0], with_grad=grad, domain="car"),
            template_errors(model, dog, ids, noises[1], with_grad=grad, domain="dog"))


@torch.no_grad()
def reallocate_shape(model, optimizer, groups, shapes_path, source_count):
    centers = model.shape_xy()
    utility = torch.zeros(len(centers), dtype=torch.float64, device=centers.device)
    difficulty, proposals = {}, {}
    for dog_id, pairs in groups:
        best, shapes, increases = [], [], []
        for car, dog, noises in pairs:
            ec, ed = _candidate_errors(model, car, dog, noises)
            best.append(((ec + ed) / 2).min())
            logits = model.router_logits(dog[0], use_goal=True)[0]
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite support routing")
            first = logits.argmax()
            logits[first] = -torch.inf
            delta = torch.zeros_like(ed)
            delta[first] = ed[logits.argmax()] - ed[first]
            increases.append(delta)
            shapes.append((_gt_shapes(model, *car[1:]) + _gt_shapes(model, *dog[1:]))[0] / 2)
        utility += torch.stack(increases).double().mean(0)
        difficulty[dog_id] = torch.stack(best).mean().item()
        proposals[dog_id] = torch.stack(shapes).mean(0)
    utility /= len(difficulty)
    target = max(difficulty, key=difficulty.get)
    proposal = proposals[target]

    source = np.load(shapes_path, mmap_mode="r")
    if source.shape != (source_count, model.future_len, 2) or source.dtype != np.float32:
        raise ValueError("Expected the complete P/8 train feature array")
    costs = torch.zeros_like(utility)
    for start in range(0, len(source), 8192):
        batch = torch.tensor(source[start:start + 8192], device=centers.device)
        dist = (batch[:, None] - centers[None]).square().mean((-1, -2))
        values, ids = dist.topk(2, largest=False)
        gap = (values[:, 1] - values[:, 0]).double()
        costs += (torch.nn.functional.one_hot(ids[:, 0], len(centers)) * gap[:, None]).sum(0)
    costs /= len(source)
    if not torch.isfinite(costs).all() or not (utility <= 0).any():
        raise ValueError("Invalid source costs or no eligible prototype")
    slot = costs.masked_fill(utility > 0, torch.inf).argmin().item()
    distance = (centers - proposal).square().mean((-1, -2))
    distance[slot] = torch.inf
    parent = distance.argmin().item()
    if not 0 < distance[parent] < torch.inf:
        raise ValueError("Invalid or duplicate replacement")
    model.shape_anchors[slot].copy_(proposal)
    model.shape_controls[slot].zero_()
    for param in (model.router.weight, model.router.bias, model.shape_controls):
        if param is not model.shape_controls:
            param[slot].copy_(param[parent])
        for name in ("exp_avg", "exp_avg_sq"):
            optimizer.state[param][name][slot].zero_()
    return {"epoch": 11, "dog": target, "difficulty": difficulty, "utility": utility.tolist(),
            "source_cost": costs.tolist(), "slot": slot, "router_parent": parent,
            "before": centers[slot].tolist(), "after": model.shape_xy()[slot].tolist()}


def _soft_terms(model, batch, errors, q):
    logits = model.router_logits(batch[0], use_goal=True)
    ce = torch.nn.functional.cross_entropy(logits, q[None], reduction="none")
    return (q @ errors).view(1), ce, logits.softmax(-1)


class PairedShapeTrainingLoss(torch.nn.Module):
    def __init__(self, model, router_loss_weight=1., pair_alignment_weight=1.):
        super().__init__()
        self.model = model
        self.router_loss_weight = router_loss_weight
        self.pair_alignment_weight = pair_alignment_weight

    def forward(self, car, dog, noises):
        mode = getattr(self.model, "shape_adaptation", None)
        if mode in ("b2", "b3"):
            ec, ed = _candidate_errors(self.model, car, dog, noises)
            q = (-(ec + ed) / 2).detach().softmax(0)
            car_error, car_classification, car_prob = _soft_terms(self.model, car, ec, q)
            dog_error, dog_classification, dog_prob = _soft_terms(self.model, dog, ed, q)
            car_labels = dog_labels = q.argmax().view(1)
            car_aux = dog_aux = q.new_zeros(1)
        else:
            car_error, car_classification, car_prob, car_labels, car_log, car_aux, car_metrics = _shape_sample_terms(
                self.model, car, noises[0], "car", use_goal=True)
            dog_error, dog_classification, dog_prob, dog_labels, dog_log, dog_aux, dog_metrics = _shape_sample_terms(
                self.model, dog, noises[1], "dog", use_goal=True)
        if len(car_error) != 1 or len(dog_error) != 1:
            raise ValueError("Paired shape training requires one reviewed pair")
        reconstruction = (car_error.mean() + dog_error.mean()) / 2
        classification = (car_classification.mean() + dog_classification.mean()) / 2
        variant = getattr(self.model, "shape_variant", "baseline")
        if variant == "sinkhorn":
            alignment = sinkhorn_divergence(
                car_log, dog_log, self.model.prototype_distances,
                epsilon=self.model.sinkhorn_epsilon, max_iterations=self.model.sinkhorn_iterations,
                tolerance=self.model.sinkhorn_tolerance).mean()
        else:
            cost = self.model.prototype_distances
            if mode:
                xy = self.model.shape_xy()
                cost = (xy.detach()[:, None] - xy.detach()[None]).square().mean((-1, -2))
                cost = cost / cost[~torch.eye(len(xy), dtype=torch.bool, device=xy.device)].mean()
            alignment = (car_prob[:, :, None] * dog_prob[:, None, :] * cost).sum((-1, -2)).mean()
        auxiliary = (car_aux.mean() + dog_aux.mean()) / 2
        if mode:
            auxiliary = (xy - self.model.shape_anchors).square().mean()
        loss = (reconstruction + self.router_loss_weight * classification
                + self.pair_alignment_weight * alignment + auxiliary)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite paired shape loss")
        info = {
            "pair_reconstruction": reconstruction.detach(),
            "car_reconstruction": car_error.mean().detach(),
            "dog_reconstruction": dog_error.mean().detach(),
            "router_loss": classification.detach(), "pair_alignment": alignment.detach(),
            "joint_loss": loss.detach(),
            "car_shape_id": car_labels[0].detach(), "dog_shape_id": dog_labels[0].detach(),
            "car_probabilities": car_prob[0].detach(), "dog_probabilities": dog_prob[0].detach(),
            "top1_agreement": (car_prob.argmax(-1) == dog_prob.argmax(-1)).item(),
        }
        if mode:
            info["anchor_loss"] = auxiliary.detach()
        if mode in ("b2", "b3"):
            info["posterior"] = q
        if variant != "baseline":
            info["auxiliary_loss"] = auxiliary.detach()
            info.update({key: ((car_metrics[key].mean() + dog_metrics[key].mean()) / 2).detach()
                         for key in SHAPE_AUXILIARY_METRICS[variant]})
        return loss, info
