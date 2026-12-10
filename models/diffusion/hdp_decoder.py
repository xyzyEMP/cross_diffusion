"""HDP-nuplan decoder, adapted from ZhengYinan-AIR/Hyper-Diffusion-Planner."""

import torch
import torch.nn as nn
from timm.models.layers import Mlp

from models.components.dit import FinalLayer, TimestepEmbedder, modulate
from models.diffusion.decoder import RouteEncoder
from models.diffusion.sampling import dpm_sampler
from models.diffusion.sde import VPSDE_linear


HDP_UPSTREAM_COMMIT = "f37cb9ffc36986510691155126a1fe7a0ea89c32"


class HDPDiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, hidden_features=4 * dim,
                       act_layer=lambda: nn.GELU(approximate="tanh"), drop=0.1)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))

    def forward(self, x, cond, y):
        shift_msa, scale_msa, gate_msa, shift_mca, scale_mca, gate_mca, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(9, dim=-1)
        q = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(q, q, q)[0]
        x = x + gate_mca.unsqueeze(1) * self.cross_attn(modulate(self.norm2(x), shift_mca, scale_mca), cond, cond)[0]
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))


class HDPDiT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model_type = "x_start"
        self.route_encoder = RouteEncoder(
            config.route_num, config.lane_len,
            drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim,
        )
        self.agent_embedding = nn.Embedding(config.future_len, config.hidden_dim)
        self.preproj = Mlp(4, hidden_features=512, out_features=config.hidden_dim,
                           act_layer=nn.GELU, drop=0.)
        self.ego_state_proj = nn.Linear(2, config.hidden_dim)
        self.t_embedder = TimestepEmbedder(config.hidden_dim)
        self.blocks = nn.ModuleList([
            HDPDiTBlock(config.hidden_dim, config.num_heads)
            for _ in range(config.decoder_depth)
        ])
        self.final_layer = FinalLayer(config.hidden_dim, 4)

    def forward(self, x, t, cross_c, route_lanes, ego_current_states):
        x = self.preproj(x) + self.agent_embedding.weight[None]
        x = x + self.ego_state_proj(ego_current_states)[:, None]
        y = self.route_encoder(route_lanes) + self.t_embedder(t)
        for block in self.blocks:
            x = block(x, cross_c, y)
        return self.final_layer(x, y)


class HDPDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.diffusion_model_type != "x_start":
            raise ValueError("HDP currently uses the official x_start prediction/supervision defaults")
        if config.guidance_fn is not None:
            raise ValueError("HDP decoder does not support DP trajectory guidance")
        self._future_len = config.future_len
        self._sde = VPSDE_linear()
        self._state_normalizer = config.state_normalizer
        self.dit = HDPDiT(config)

    @property
    def sde(self):
        return self._sde

    def forward(self, encoder_outputs, inputs, initial_noise=None, with_grad=False):
        if inputs.get("score_correction_fn") is not None:
            raise ValueError("HDP decoder does not support DP score corrections")
        context = encoder_outputs["encoding"]
        conditions = {
            "cross_c": context,
            "route_lanes": inputs["route_lanes"],
            "ego_current_states": inputs["ego_current_state"][:, 4:6],
        }
        if self.training or ("sampled_trajectories" in inputs and "diffusion_time" in inputs):
            if initial_noise is not None or with_grad:
                raise ValueError("HDP sampling options are unavailable in the supervised branch")
            return {"score": self.dit(inputs["sampled_trajectories"], inputs["diffusion_time"], **conditions)}
        expected_shape = (context.shape[0], self._future_len, 4)
        if initial_noise is None:
            xT = torch.randn(expected_shape, device=context.device) * 0.1
        else:
            if not isinstance(initial_noise, torch.Tensor):
                raise TypeError("initial_noise must be a tensor")
            if tuple(initial_noise.shape) != expected_shape:
                raise ValueError(f"initial_noise must have shape {expected_shape}, got {tuple(initial_noise.shape)}")
            if initial_noise.device != context.device or initial_noise.dtype != context.dtype:
                raise ValueError("initial_noise must match the conditioning tensor's device and dtype")
            if not torch.isfinite(initial_noise).all():
                raise ValueError("initial_noise must contain only finite values")
            xT = initial_noise
        x0 = dpm_sampler(self.dit, xT, other_model_params=conditions,
                         dpm_solver_params={}, model_wrapper_params={}, with_grad=with_grad)
        increments = self._state_normalizer.inverse(x0)
        trajectory = torch.cat([increments[..., :2].cumsum(dim=-2), increments[..., 2:]], dim=-1)
        # Preserve the existing evaluation API's ego-agent axis.
        return {"prediction": trajectory[:, None]}
