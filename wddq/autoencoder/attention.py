import einops as eo
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from wddq.nn import FusedLinear, ReLU2, RMSNorm, RoPENd, mpparam


class SpatialAttentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    head_dim: int
    dwconv: bool
    rope_min_freq: float = 0.20
    rope_max_freq: float = 20.0
    rope_p_zero_freqs: float = 0.25
    rope_scale_with_resolution: bool
    mlp_expand: int = 2


def spatial_rotations(
    rope: RoPENd,
    nh: int,
    nw: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    hlim, wlim = (nh / nw) ** 0.5, (nw / nh) ** 0.5
    hh = torch.linspace(-hlim, hlim, nh, device=device)[:, None]
    ww = torch.linspace(-wlim, wlim, nw, device=device)[None, :]
    hh, ww = hh.expand(nh, nw), ww.expand(nh, nw)
    pos_N2 = eo.rearrange(
        torch.stack((hh, ww), dim=-1), "nh nw P -> (nh nw) P", **dict(nh=nh, nw=nw, P=2)
    )
    cos, sin = rope.precompute_rotations(pos_N2)
    return cos.to(dtype), sin.to(dtype)


class CanonMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_dim: int,
        dwconv: bool,
        in_affine: bool = False,
        exnorm: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.exnorm = exnorm

        if dwconv:
            dwconv_weight = torch.zeros(mlp_dim, 1, 9) / 3.0
            dwconv_weight[..., 4] = 1.0
            self.dwconv_weight = nn.Parameter(dwconv_weight)
            self.dwconv_weight._group = "low_rank"  # type: ignore
            self.dwconv_weight._no_weight_decay = True  # type: ignore
        self.in_norm = RMSNorm(dim, affine=in_affine)
        self.up_proj = FusedLinear(dim, mlp_dim)
        self.activation = ReLU2()
        self.down_proj = FusedLinear(mlp_dim, dim, zero_init=True)

    def forward(self, input_BHWC: Tensor, mod_BD: Tensor | None) -> Tensor:
        x_BHWC = self.in_norm(input_BHWC)
        if mod_BD is not None:
            x_BHWC = x_BHWC * mod_BD[:, None, None, :]

        x_BHWC = self.up_proj(x_BHWC)
        if self.dwconv_weight is not None:
            x_BHWC = F.conv2d(
                x_BHWC.movedim(-1, -3),
                self.dwconv_weight.type_as(input_BHWC).view(self.mlp_dim, 1, 3, 3),
                padding=1,
                groups=self.mlp_dim,
            ).movedim(-3, -1)
        x_BHWC = self.activation(x_BHWC)
        x_BHWC = self.down_proj(x_BHWC)

        if self.exnorm:
            post_scale = x_BHWC.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
            return post_scale * (input_BHWC + x_BHWC)
        else:
            return input_BHWC + x_BHWC


class SpatialAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        head_dim: int,
        in_affine: bool,
        dwconv: bool,
        rope: RoPENd,
        mlp_expand: int | None,
        exnorm: bool,
    ):
        super().__init__()
        assert dim % head_dim == 0
        assert head_dim % 2 == 0
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.n_heads = dim // head_dim
        self.exnorm = exnorm

        self.in_norm = RMSNorm(dim, affine=in_affine)
        self.qkvo_weight = nn.Parameter(mpparam(4, dim, dim))
        with torch.no_grad():
            self.qkvo_weight[-1].zero_()

        if dwconv:
            # Initialize to identity
            dwconv_weight = torch.zeros(3 * dim, 1, 9) / 3.0
            dwconv_weight[..., 4] = 1.0
            self.dwconv_weight = nn.Parameter(dwconv_weight)
            self.dwconv_weight._group = "low_rank"  # type: ignore
            self.dwconv_weight._no_weight_decay = True  # type: ignore
        else:
            self.dwconv_weight = None

        self.qk_norm = RMSNorm(head_dim, affine=False)
        self.q_scale = nn.Parameter(torch.zeros(self.n_heads, 1))
        self.q_scale._group = "scalar"  # type: ignore
        self.rope = rope

        if mlp_expand is not None:
            self.mlp = CanonMLP(
                dim, dim * mlp_expand, dwconv=dwconv, in_affine=in_affine, exnorm=exnorm
            )
        else:
            self.mlp = None

    def forward(
        self,
        inputs_BHWC: Tensor,
        mod_BD: Tensor | None,
        rotations: tuple[Tensor, Tensor],
    ):
        B, H, W, _ = inputs_BHWC.shape
        dtype = inputs_BHWC.dtype

        x_BHWC = self.in_norm(inputs_BHWC)
        if mod_BD is not None:
            x_BHWC = x_BHWC * mod_BD[:, None, None, :]
        qkv_BHWC = x_BHWC @ self.qkvo_weight[:3].to(dtype).flatten(0, 1).t()
        if self.dwconv_weight is not None:
            qkv_BHWC = F.conv2d(
                qkv_BHWC.movedim(-1, -3),
                self.dwconv_weight.to(dtype).view(self.dim * 3, 1, 3, 3),
                padding=1,
                groups=self.dim * 3,
            ).movedim(-3, -1)
        q_BNhd, k_BNhd, v_BNhd = eo.rearrange(
            qkv_BHWC,
            "B H W (h d) -> B (H W) h d",
            **dict(B=B, h=3 * self.n_heads, d=self.head_dim),
        ).chunk(3, dim=-2)
        q_BNhd = self.qk_norm(q_BNhd) * self.q_scale.to(dtype).add(1)
        k_BNhd = self.qk_norm(k_BNhd)
        q_BNhd = self.rope(q_BNhd, *rotations)
        k_BNhd = self.rope(k_BNhd, *rotations)
        o_BNhd = F.scaled_dot_product_attention(
            q_BNhd.transpose(1, 2), k_BNhd.transpose(1, 2), v_BNhd.transpose(1, 2)
        ).transpose(1, 2)
        o_BNC = o_BNhd.flatten(2, 3) @ self.qkvo_weight[-1].to(dtype).t()
        o_BHWC = o_BNC.unflatten(1, (H, W))

        if self.exnorm:
            post_scale = o_BHWC.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
            output_BHWC = post_scale * (inputs_BHWC + o_BHWC)
        else:
            output_BHWC = inputs_BHWC + o_BHWC

        if self.mlp is not None:
            output_BHWC = self.mlp(output_BHWC, mod_BD=mod_BD)
        return output_BHWC
