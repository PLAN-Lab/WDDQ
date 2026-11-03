import einops as eo
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from wddq.nn import RMSNorm, RoPENd, mpparam


class SpatialAttentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    head_dim: int
    rope_min_freq: float = 0.50
    rope_max_freq: float = 50.0
    rope_p_zero_freqs: float = 0.25


def spatial_rotations(
    rope: RoPENd,
    input_size_hw: tuple[int, int],
    n_registers: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    nh, nw = input_size_hw
    hlim, wlim = (nh / nw) ** 0.5, (nw / nh) ** 0.5
    hh = torch.linspace(-hlim, hlim, nh, device=device)[:, None]
    ww = torch.linspace(-wlim, wlim, nw, device=device)[None, :]
    hh, ww = hh.expand(nh, nw), ww.expand(nh, nw)
    pos_N2 = eo.rearrange(
        torch.stack((hh, ww), dim=-1), "nh nw P -> (nh nw) P", **dict(nh=nh, nw=nw, P=2)
    )
    pos_N2 = torch.cat([pos_N2.new_zeros(n_registers, 2), pos_N2], dim=0)
    cos, sin = rope.precompute_rotations(pos_N2)
    return cos.to(dtype), sin.to(dtype)


class SpatialAttention(nn.Module):
    def __init__(
        self,
        input_size_hw: tuple[int, int],
        n_registers: int,
        dim: int,
        head_dim: int,
        rope: RoPENd,
        exnorm: bool,
    ):
        super().__init__()
        assert dim % head_dim == 0
        assert head_dim % 2 == 0
        super().__init__()
        self.n_registers = n_registers
        self.nh, self.nw = input_size_hw
        self.dim = dim
        self.head_dim = head_dim
        self.n_heads = dim // head_dim
        self.exnorm = exnorm

        self.in_norm = RMSNorm(dim, affine=False)
        self.qkvo_weight = mpparam(4, dim, dim)
        with torch.no_grad():
            self.qkvo_weight[-1].zero_()

        self.qk_norm = RMSNorm(head_dim, affine=False)
        self.q_scale = nn.Parameter(torch.zeros(self.n_heads, 1))
        self.q_scale._group = "scalar"  # type: ignore
        self.rope = rope

    def forward(
        self, inputs_BTND: Tensor, mod_BTD: Tensor, rotations: tuple[Tensor, Tensor]
    ):
        B, T, N, D = inputs_BTND.shape
        dtype = inputs_BTND.dtype

        x_BTND = self.in_norm(inputs_BTND) * mod_BTD[:, :, None, :]
        qkv_weight = self.qkvo_weight[:3].to(dtype).flatten(0, 1)
        qkv_BND = (x_BTND @ qkv_weight.t()).flatten(0, 1)
        assert qkv_BND.shape == (B * T, N, 3 * D)

        q_BNhd, k_BNhd, v_BNhd = qkv_BND.unflatten(
            -1, (3 * self.n_heads, self.head_dim)
        ).chunk(3, dim=-2)
        q_BNhd = self.qk_norm(q_BNhd) * self.q_scale.to(dtype).add(1)
        k_BNhd = self.qk_norm(k_BNhd)
        q_BNhd = self.rope(q_BNhd, *rotations)
        k_BNhd = self.rope(k_BNhd, *rotations)
        o_BNhd = F.scaled_dot_product_attention(
            q_BNhd.transpose(1, 2), k_BNhd.transpose(1, 2), v_BNhd.transpose(1, 2)
        ).transpose(1, 2)
        o_BND = o_BNhd.flatten(2, 3) @ self.qkvo_weight[-1].to(dtype).t()
        o_BTND = o_BND.unflatten(0, (B, T))

        if self.exnorm:
            post_scale = o_BTND.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
            return post_scale * (inputs_BTND + o_BTND)
        return inputs_BTND + o_BTND
