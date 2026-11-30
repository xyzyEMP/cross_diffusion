"""Default x_start HDP-nuplan objective with the existing target valid mask."""

import torch


def trajectory_increments(trajectory):
    xy = torch.diff(trajectory[..., :2], dim=-2,
                    prepend=torch.zeros_like(trajectory[:, :1, :2]))
    return torch.cat([xy, trajectory[..., 2:]], dim=-1)


def detached_integral(u, detach_window_size):
    # Preserve upstream f37cb9f's channel-axis slices, including its full XY gradient.
    cum_detach = torch.cumsum(u.detach(), dim=-2)
    cum_normal = torch.cumsum(u, dim=-2)
    shifted = torch.roll(cum_normal, shifts=detach_window_size, dims=-2)
    shifted[:, :, :detach_window_size] = 0
    cum_detach_shifted = torch.roll(cum_detach, shifts=detach_window_size, dims=-2)
    cum_detach_shifted[:, :, :detach_window_size] = 0
    return cum_detach_shifted + cum_normal - shifted


def hdp_loss(model, config, inputs, trajectory, mask):
    target = config.state_normalizer(trajectory_increments(trajectory))
    t = torch.rand(len(trajectory), device=trajectory.device) * .999 + .001
    mean, std = model.sde.marginal_prob(target, t)
    noisy = mean + std.reshape(len(trajectory), 1, 1) * torch.randn_like(target)
    _, output = model({**inputs, "sampled_trajectories": noisy, "diffusion_time": t})
    pred = output["score"]
    diffusion = (pred - target).square().sum(-1)
    xy = detached_integral(config.state_normalizer.inverse(pred)[..., :2], 10)
    waypoints = (xy - trajectory[..., :2]).square().sum(-1)
    loss = ((diffusion + config.planning_hybrid_loss * waypoints) * mask).sum() / mask.sum().clamp_min(1)
    if not torch.isfinite(loss):
        raise ValueError("HDP loss is not finite")
    return loss
