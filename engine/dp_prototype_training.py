"""Paired reconstruction and routing through the DP sampler."""

import torch


def combine_pair_errors(car_error, dog_error, reduction="mean"):
    if reduction == "mean":
        return (car_error + dog_error) / 2
    if reduction == "max":
        return torch.maximum(car_error, dog_error)
    raise ValueError(f"Unknown pair error reduction: {reduction}")


def template_errors(model, batch, ids, neighbor_noise, *, with_grad=False):
    inputs, target, mask = batch
    if len(target) != 1 or not mask.any() or mask.shape != target.shape[:2]:
        raise ValueError("Template reconstruction requires one sample with valid future frames")
    repeated = {key: value.expand(len(ids), *value.shape[1:]).contiguous() for key, value in inputs.items()}
    neighbors = neighbor_noise.expand(len(ids), *neighbor_noise.shape[1:])
    prediction = model.template_predictions(repeated, ids, neighbors, with_grad=with_grad)[:, 0]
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
    def __init__(self, model, stage, *, train_features=False, pair_error_reduction="mean"):
        super().__init__()
        if stage not in ("templates", "router"):
            raise ValueError(f"Unknown paired training stage: {stage}")
        self.model = model
        self.stage = stage
        self.train_features = train_features
        self.pair_error_reduction = pair_error_reduction

    def forward(self, car, dog, noises, posterior, ids=None):
        if self.stage == "router":
            return paired_router_loss(self.model, car, dog, posterior,
                                      train_features=self.train_features)
        if ids is None:
            ids = torch.arange(len(self.model.noise_templates), device=self.model.noise_templates.device)
        car_error = template_errors(self.model, car, ids, noises[0], with_grad=True)
        dog_error = template_errors(self.model, dog, ids, noises[1], with_grad=True)
        joint_error = combine_pair_errors(car_error, dog_error, self.pair_error_reduction)
        return (posterior[ids] * joint_error).sum(), None
