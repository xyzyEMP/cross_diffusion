from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint


def _repeat_condition(condition, count):
    if isinstance(condition, torch.Tensor):
        if condition.ndim == 0 or condition.shape[0] != 1:
            raise ValueError("condition tensors must have leading batch size 1")
        return condition.expand(count, *condition.shape[1:])
    if isinstance(condition, tuple):
        return tuple(_repeat_condition(value, count) for value in condition)
    raise ValueError("model.condition must return a tuple of batch-first tensors")


def _pair_forward(model, car_condition, dog_condition, z, car_target, dog_target,
                  car_y, dog_y, car_mask, dog_mask):
    car_prediction = model.generate(car_condition, z)
    dog_prediction = model.generate(dog_condition, z)
    expected = (len(z), z.shape[1], 4)
    if (car_prediction.shape != expected or dog_prediction.shape != expected
            or not torch.isfinite(car_prediction).all() or not torch.isfinite(dog_prediction).all()):
        raise ValueError(f"model.generate must return finite physical trajectories {expected}")
    car_normalized = (model.normalize_target(car_prediction) - car_target).square().sum(dim=-1)
    dog_normalized = (model.normalize_target(dog_prediction) - dog_target).square().sum(dim=-1)
    car_error = (car_normalized * car_mask).sum(dim=-1) / car_mask.sum(dim=-1)
    dog_error = (dog_normalized * dog_mask).sum(dim=-1) / dog_mask.sum(dim=-1)
    car_xy = torch.linalg.vector_norm(car_prediction[..., :2] - car_y[..., :2], dim=-1)
    dog_xy = torch.linalg.vector_norm(dog_prediction[..., :2] - dog_y[..., :2], dim=-1)
    car_xy = (car_xy * car_mask).sum(dim=-1) / car_mask.sum(dim=-1)
    dog_xy = (dog_xy * dog_mask).sum(dim=-1) / dog_mask.sum(dim=-1)
    return car_error, dog_error, car_xy, dog_xy


def invert_pair(model, car_batch, dog_batch, *, steps, lr, regularization, temperature,
                generator, chunk_size):
    if type(steps) is not int or steps < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("steps and chunk_size must be positive integers")
    if not all(math.isfinite(value) for value in (lr, regularization, temperature)) or lr <= 0 or regularization < 0 or temperature <= 0:
        raise ValueError("lr and temperature must be positive; regularization must be nonnegative")
    centers = model.bank.centers
    if (not isinstance(centers, torch.Tensor) or centers.ndim != 2 or len(centers) < 1
            or centers.shape[1] < 1 or not torch.isfinite(centers).all()):
        raise ValueError("model.bank.centers must be finite [K,d]")

    def validate_batch(batch, name):
        if not isinstance(batch, (tuple, list)) or len(batch) != 3:
            raise ValueError(f"{name}_batch must be (inputs, y, mask)")
        inputs, y, mask = batch
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError(f"{name} inputs must be a nonempty scene dictionary")
        if (not isinstance(y, torch.Tensor) or y.ndim != 3 or y.shape[0] != 1
                or y.shape[-1] != 4 or not torch.isfinite(y).all()):
            raise ValueError(f"{name} y must be finite [1,T,4]")
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.shape != y.shape[:2] or not mask.any()):
            raise ValueError(f"{name} mask must be nonempty bool [1,T]")
        return inputs, y, mask

    car_inputs, car_y, car_mask = validate_batch(car_batch, "car")
    dog_inputs, dog_y, dog_mask = validate_batch(dog_batch, "dog")
    if car_y.shape[1] != dog_y.shape[1]:
        raise ValueError("car and dog targets must have the same T")

    module_modes = {module: module.training for module in model.modules()}
    parameters = list(model.parameters())
    grad_modes = [parameter.requires_grad for parameter in parameters]
    model.eval()
    model.requires_grad_(False)
    try:
        with torch.no_grad():
            car_condition, dog_condition = model.condition(car_inputs), model.condition(dog_inputs)
            dog_features = model.features(dog_condition)
            car_target, dog_target = model.normalize_target(car_y), model.normalize_target(dog_y)
        if (not isinstance(dog_features, torch.Tensor) or dog_features.shape[0] != 1
                or dog_features.ndim != 2 or not torch.isfinite(dog_features).all()):
            raise ValueError("model.features must return finite [1,F]")
        if car_target.shape != dog_target.shape or car_target.shape != (1, car_y.shape[1], 4):
            raise ValueError("model.normalize_target must preserve target shape [1,T,4]")

        count, dim = len(centers), centers.shape[1]
        device, dtype = centers.device, centers.dtype
        # Draw all perturbations up front so chunk size cannot change the fitted inputs.
        epsilon = torch.randn((count, car_y.shape[1], 4), device=device, dtype=dtype, generator=generator)
        initial_car = torch.empty(count, device=device, dtype=dtype)
        initial_dog = torch.empty_like(initial_car)
        initial_car_xy = torch.empty_like(initial_car)
        initial_dog_xy = torch.empty_like(initial_car)
        final_car = torch.empty_like(initial_car)
        final_dog = torch.empty_like(initial_car)
        final_car_xy = torch.empty_like(initial_car)
        final_dog_xy = torch.empty_like(initial_car)
        gradient_norm = torch.empty_like(initial_car)
        latent_offsets = torch.empty((count, dim), device=device, dtype=dtype)

        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            ids = torch.arange(start, stop, device=device, dtype=torch.long)
            size = stop - start
            car_cond, dog_cond = _repeat_condition(car_condition, size), _repeat_condition(dog_condition, size)
            car_y_norm, dog_y_norm = car_target.expand(size, -1, -1), dog_target.expand(size, -1, -1)
            car_valid, dog_valid = car_mask.expand(size, -1), dog_mask.expand(size, -1)
            u = torch.zeros((size, dim), device=device, dtype=dtype, requires_grad=True)
            optimizer = torch.optim.Adam([u], lr=lr)
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                z = model.bank(ids, u, epsilon[start:stop])
                car_error, dog_error, car_xy, dog_xy = _pair_forward(
                    model, car_cond, dog_cond, z, car_y_norm, dog_y_norm,
                    car_y.expand(size, -1, -1), dog_y.expand(size, -1, -1), car_valid, dog_valid)
                if step == 0:
                    initial_car[start:stop], initial_dog[start:stop] = car_error.detach(), dog_error.detach()
                    initial_car_xy[start:stop], initial_dog_xy[start:stop] = car_xy.detach(), dog_xy.detach()
                loss = car_error + dog_error + regularization * u.square().sum(dim=-1)
                if not torch.isfinite(loss).all():
                    raise ValueError("prototype inversion loss is not finite")
                loss.sum().backward()
                norms = u.grad.norm(dim=-1)
                if not torch.isfinite(norms).all():
                    raise ValueError("prototype inversion gradients are not finite")
                if step == 0:
                    gradient_norm[start:stop] = norms.detach()
                optimizer.step()

            with torch.no_grad():
                if not torch.isfinite(u).all():
                    raise ValueError("prototype latent offsets are not finite")
                z = model.bank(ids, u, epsilon[start:stop])
                car_error, dog_error, car_xy, dog_xy = _pair_forward(
                    model, car_cond, dog_cond, z, car_y_norm, dog_y_norm,
                    car_y.expand(size, -1, -1), dog_y.expand(size, -1, -1), car_valid, dog_valid)
                final_car[start:stop], final_dog[start:stop] = car_error, dog_error
                final_car_xy[start:stop], final_dog_xy[start:stop] = car_xy, dog_xy
                latent_offsets[start:stop] = u

        pair_error = final_car + final_dog
        objective = pair_error + regularization * latent_offsets.square().sum(dim=-1)
        prototype_weights = torch.softmax(-objective / temperature, dim=0)
        return {
            "scene_features": dog_features[0].detach().cpu(),
            "prototype_weights": prototype_weights.detach().cpu(),
            "latent_offsets": latent_offsets.detach().cpu(),
            "row_weights": torch.tensor(1.0),
            "epsilon": epsilon.detach().cpu(),
            "diagnostics": {
                "car_initial_normalized_error": initial_car.detach().cpu(),
                "dog_initial_normalized_error": initial_dog.detach().cpu(),
                "car_initial_xy_ade": initial_car_xy.detach().cpu(),
                "dog_initial_xy_ade": initial_dog_xy.detach().cpu(),
                "car_final_normalized_error": final_car.detach().cpu(),
                "dog_final_normalized_error": final_dog.detach().cpu(),
                "car_final_xy_ade": final_car_xy.detach().cpu(),
                "dog_final_xy_ade": final_dog_xy.detach().cpu(),
                "pair_final_normalized_error": pair_error.detach().cpu(),
                "pair_final_regularized_objective": objective.detach().cpu(),
                "initial_latent_gradient_norm": gradient_norm.detach().cpu(),
            },
        }
    finally:
        for parameter, state in zip(parameters, grad_modes):
            parameter.requires_grad_(state)
        for module, training in module_modes.items():
            module.training = training


def joint_prototype_loss(model, car_batch, dog_batch, *, steps, lr, regularization,
                         temperature, generator, chunk_size, return_routing=False, train_condition=False):
    """Reconstruct a reviewed pair with fixed offsets and posterior from the inner inversion."""
    fitted = invert_pair(
        model, car_batch, dog_batch, steps=steps, lr=lr,
        regularization=regularization, temperature=temperature,
        generator=generator, chunk_size=chunk_size,
    )
    centers = model.bank.centers
    car_inputs, car_y, car_mask = car_batch
    dog_inputs, dog_y, dog_mask = dog_batch
    with torch.set_grad_enabled(torch.is_grad_enabled() and train_condition):
        car_condition = model.condition(car_inputs)
        dog_condition = model.condition(dog_inputs)
    with torch.no_grad():
        car_target, dog_target = model.normalize_target(car_y), model.normalize_target(dog_y)

    weights = fitted["prototype_weights"].to(centers)
    offsets = fitted["latent_offsets"].to(centers)
    epsilon = fitted["epsilon"].to(centers)

    def reconstruct(z, posterior):
        count = len(z)
        car_error, dog_error, _, _ = _pair_forward(
            model, _repeat_condition(car_condition, count), _repeat_condition(dog_condition, count),
            z, car_target, dog_target, car_y, dog_y, car_mask, dog_mask)
        return ((car_error + dog_error) * posterior).sum()

    losses = []
    for start in range(0, len(centers), chunk_size):
        stop = min(start + chunk_size, len(centers))
        ids = torch.arange(start, stop, device=centers.device)
        z = model.bank(ids, offsets[start:stop], epsilon[start:stop])
        losses.append(checkpoint(reconstruct, z, weights[start:stop], use_reentrant=False))
    loss = torch.stack(losses).sum()
    if not torch.isfinite(loss):
        raise ValueError("joint prototype reconstruction loss is not finite")
    if return_routing:
        return loss, fitted["scene_features"].to(centers).reshape(1, -1), weights.to(centers).reshape(1, -1)
    return loss
