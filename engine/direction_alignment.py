import math

import torch


def direction_factors(trajectories, horizons, task_frame_yaw, eps=0.01):
    if not isinstance(trajectories, torch.Tensor) or trajectories.ndim != 4 or trajectories.shape[-1] != 4:
        raise ValueError("trajectories must have shape [B, K, T, 4]")
    batch, samples, steps, _ = trajectories.shape
    if samples < 1 or steps < 1:
        raise ValueError("trajectories must contain at least one sample and timestep")
    if not isinstance(horizons, torch.Tensor) or horizons.shape != (batch,):
        raise ValueError("horizons must have shape [B]")
    if horizons.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("horizons must have an integer dtype")
    if not isinstance(task_frame_yaw, torch.Tensor) or task_frame_yaw.shape != (batch,):
        raise ValueError("task_frame_yaw must have shape [B]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not torch.isfinite(trajectories).all() or not torch.isfinite(task_frame_yaw).all():
        raise ValueError("trajectories and task_frame_yaw must be finite")
    if torch.any(horizons < 1) or torch.any(horizons > steps):
        raise ValueError(f"horizons must be between 1 and {steps}")

    indices = (horizons.to(device=trajectories.device, dtype=torch.long) - 1)[:, None, None, None]
    endpoints = trajectories.gather(2, indices.expand(batch, samples, 1, 4)).squeeze(2)[..., :2]
    yaw = task_frame_yaw.to(device=trajectories.device, dtype=trajectories.dtype)[:, None]
    x, y = endpoints.unbind(dim=-1)
    forward = yaw.cos() * x + yaw.sin() * y
    lateral = -yaw.sin() * x + yaw.cos() * y
    denom = (forward.square() + lateral.square() + eps ** 2).sqrt()
    return torch.stack((forward / denom, lateral / denom), dim=-1)


def directional_mmd(a, b, bandwidth=1.0):
    if not isinstance(a, torch.Tensor) or a.ndim != 3 or a.shape[-1] != 2:
        raise ValueError("a must have shape [B, K, 2]")
    if not isinstance(b, torch.Tensor) or b.ndim != 3 or b.shape[0] != a.shape[0] or b.shape[-1] != 2:
        raise ValueError("b must have shape [B, K, 2] with the same batch size as a")
    if a.shape[1] < 1 or b.shape[1] < 1:
        raise ValueError("a and b must contain at least one sample")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("a and b must be finite")

    def kernel(x, y):
        mean_squared_distance = (x[:, :, None, :] - y[:, None, :, :]).square().mean(dim=-1)
        return torch.exp(-mean_squared_distance / (2 * bandwidth ** 2))

    per_batch = (
        kernel(a, a).mean(dim=(1, 2))
        + kernel(b, b).mean(dim=(1, 2))
        - 2 * kernel(a, b).mean(dim=(1, 2))
    )
    return per_batch.clamp_min(0).mean()


def alignment_loss(
    model,
    dog_inputs,
    car_inputs,
    dog_horizons,
    car_horizons,
    dog_frame_yaw,
    car_frame_yaw,
    *,
    num_samples=8,
    bandwidth=1.0,
    generator,
):
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    if not dog_inputs or not car_inputs or "ego_current_state" not in dog_inputs or "ego_current_state" not in car_inputs:
        raise ValueError("both input dictionaries must contain ego_current_state")
    batch = dog_inputs["ego_current_state"].shape[0]
    if car_inputs["ego_current_state"].shape[0] != batch:
        raise ValueError("dog and car inputs must have the same batch size")
    future_len = model.decoder.decoder._future_len
    agents = 1 + model.decoder.decoder._predicted_neighbor_num

    def repeated_inputs(inputs):
        if any(not isinstance(value, torch.Tensor) or value.shape[0] != batch for value in inputs.values()):
            raise ValueError("all model inputs must be tensors with leading batch dimension B")
        return {key: value.repeat_interleave(num_samples, dim=0) for key, value in inputs.items()}

    dog_repeated = repeated_inputs(dog_inputs)
    car_repeated = repeated_inputs(car_inputs)
    reference = dog_inputs["ego_current_state"]

    def sample(inputs):
        noise = torch.randn(
            (batch * num_samples, agents, future_len, 4),
            device=reference.device,
            dtype=reference.dtype,
            generator=generator,
        ) * 0.5
        prediction = model.sample(inputs, noise, with_grad=True)
        expected = (batch * num_samples, agents, future_len, 4)
        if not isinstance(prediction, torch.Tensor) or tuple(prediction.shape) != expected:
            raise ValueError(f"model.sample must return shape {expected}")
        return prediction[:, 0].reshape(batch, num_samples, future_len, 4)

    was_training = model.training
    model.eval()
    try:
        dog_trajectories = sample(dog_repeated)
        car_trajectories = sample(car_repeated)
        dog_factors = direction_factors(dog_trajectories, dog_horizons, dog_frame_yaw)
        car_factors = direction_factors(car_trajectories, car_horizons, car_frame_yaw)
        return directional_mmd(dog_factors, car_factors, bandwidth=bandwidth)
    finally:
        model.train(was_training)
