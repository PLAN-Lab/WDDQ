from typing import Literal

import einops as eo
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from wddq.nn import FusedLinear, RMSNorm, RoPENd

from .attention import (
    SpatialAttentionBlock,
    SpatialAttentionConfig,
    spatial_rotations,
)
from .conv import ConvBlock


class Downsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, in_norm: bool, factor: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.factor = factor

        if in_norm:
            self.norm = RMSNorm(in_dim * factor * factor, affine=True)
        else:
            self.norm = None
        self.proj = FusedLinear(in_dim * factor * factor, out_dim, gain=1.0)

    def forward(self, input_BHWC: Tensor):
        x_BHWC = eo.rearrange(
            input_BHWC,
            "b (h fh) (w fw) c -> b h w (fh fw c)",
            fh=self.factor,
            fw=self.factor,
        )
        if self.norm is not None:
            x_BHWC = self.norm(x_BHWC)
        x_BHWC = self.proj(x_BHWC)
        return x_BHWC


class EncoderBlocks(nn.Module):
    def __init__(
        self,
        input_size_HW: tuple[int, int],
        patch_size_hw: tuple[int, int],
        dims: list[int],
        n_blocks: list[int],
        block_types: list[Literal["conv", "attn"]],
        conditional: bool,
        spatial_cfg: SpatialAttentionConfig,
        exnorm: bool,
    ):
        super().__init__()
        self.H, self.W = input_size_HW
        self.ph, self.pw = patch_size_hw
        self.nh, self.nw = self.H // self.ph, self.W // self.pw
        self.dims = dims
        self.n_blocks = n_blocks
        self.block_types = block_types
        self.conditional = conditional
        self.n_blocks = n_blocks
        self.spatial_cfg = spatial_cfg
        self.exnorm = exnorm

        assert len(dims) == len(n_blocks) == len(block_types)
        self.n_levels = len(dims)
        self.model_downsample = 2 ** (self.n_levels - 1)
        assert self.H % self.ph == 0
        assert self.W % self.pw == 0
        assert self.ph % self.model_downsample == 0
        assert self.pw % self.model_downsample == 0

        self.blocks = nn.ModuleList()
        self.ropes = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i, (dim, nb, block_type) in enumerate(zip(dims, n_blocks, block_types)):
            level_blocks = nn.ModuleList()
            if block_type == "attn":
                freq_scale = (
                    1
                    if not spatial_cfg.rope_scale_with_resolution
                    else 2 ** (self.n_levels - i - 1)
                )
                rope = RoPENd(
                    n_heads=dim // spatial_cfg.head_dim,
                    head_dim=spatial_cfg.head_dim,
                    pos_dim=2,
                    min_freq=spatial_cfg.rope_min_freq * freq_scale,
                    max_freq=spatial_cfg.rope_max_freq * freq_scale,
                    p_zero_freqs=spatial_cfg.rope_p_zero_freqs,
                )
                self.ropes.append(rope)
            else:
                self.ropes.append(nn.Identity())

            for _ in range(nb):
                if block_type == "conv":
                    block = ConvBlock(
                        dim=dim,
                        inner_dim=dim * spatial_cfg.mlp_expand,
                        kernel_size=3,
                        in_affine=not conditional,
                        exnorm=exnorm,
                    )
                else:
                    block = SpatialAttentionBlock(
                        dim=dim,
                        head_dim=spatial_cfg.head_dim,
                        in_affine=not conditional,
                        dwconv=spatial_cfg.dwconv,
                        rope=rope,
                        mlp_expand=spatial_cfg.mlp_expand,
                        exnorm=exnorm,
                    )
                level_blocks.append(block)
            self.blocks.append(level_blocks)

            if i < self.n_levels - 1:
                self.downsamples.append(Downsample(dim, dims[i + 1], in_norm=False))

    def precompute_caches(self, device: torch.device | str, dtype: torch.dtype):
        self.rotations = {}
        for i, rope in enumerate(self.ropes):
            if isinstance(rope, RoPENd):
                nh = self.nh * (2 ** (self.n_levels - i - 1))
                nw = self.nw * (2 ** (self.n_levels - i - 1))
                self.rotations[i] = spatial_rotations(
                    rope, nh=nh, nw=nw, device=device, dtype=dtype
                )
        self.device = device
        self.dtype = dtype

    def forward(
        self, x_BhwD: Tensor, modulation: list[Tensor] | None
    ) -> tuple[Tensor, list[Tensor]]:
        assert (modulation is None) != self.conditional

        skips = []
        for i, level_blocks in enumerate(self.blocks):
            mod_BD = modulation[i] if modulation is not None else None
            for block in level_blocks:  # type: ignore
                if isinstance(block, SpatialAttentionBlock):
                    x_BhwD = block(x_BhwD, mod_BD=mod_BD, rotations=self.rotations[i])
                else:
                    x_BhwD = block(x_BhwD, mod_BD=mod_BD)
            if i < self.n_levels - 1:
                skips.append(x_BhwD)
                x_BhwD = self.downsamples[i](x_BhwD)
        assert x_BhwD.dtype == self.dtype
        return x_BhwD, skips


class Encoder(nn.Module):
    def __init__(
        self,
        input_size_HW: tuple[int, int],
        patch_size_thw: tuple[int, int, int],
        dims: list[int],
        n_blocks: list[int],
        block_types: list[Literal["conv", "attn"]],
        spatial_cfg: SpatialAttentionConfig,
        exnorm: bool,
        latent_dim: int,
    ):
        super().__init__()
        self.H, self.W = input_size_HW
        self.pt, self.ph, self.pw = patch_size_thw
        self.nh, self.nw = self.H // self.ph, self.W // self.pw
        self.dims = dims
        self.n_blocks = n_blocks
        self.block_types = block_types
        self.spatial_cfg = spatial_cfg
        self.exnorm = exnorm
        self.latent_dim = latent_dim

        assert len(dims) == len(n_blocks) == len(block_types)
        self.n_levels = len(dims)
        self.model_downsample = 2 ** (self.n_levels - 1)
        assert self.H % self.ph == 0
        assert self.W % self.pw == 0
        assert self.ph % self.model_downsample == 0
        assert self.pw % self.model_downsample == 0

        self.in_proj = FusedLinear(
            self.pt * (self.ph // self.model_downsample) * (self.pw // self.model_downsample) * 3,
            dims[0],
        )
        self.in_proj.weight._group = "low_rank"
        self.in_proj.weight._no_weight_decay = True

        self.blocks = EncoderBlocks(
            input_size_HW=input_size_HW,
            patch_size_hw=patch_size_thw[1:],
            dims=dims,
            n_blocks=n_blocks,
            block_types=block_types,
            conditional=False,
            spatial_cfg=spatial_cfg,
            exnorm=exnorm,
        )

        self.latent_proj = FusedLinear(dims[-1], latent_dim)
        self.latent_proj.weight._group = "low_rank"
        self.latent_proj.weight._no_weight_decay = True

    def precompute_caches(self, device: torch.device | str, dtype: torch.dtype):
        self.blocks.precompute_caches(device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype

    def forward(self, inputs_BpHWC: Tensor) -> tuple[Tensor, Tensor]:
        _, pt, _, _, _ = inputs_BpHWC.shape
        assert pt == self.pt

        x_BhwD = eo.rearrange(
            inputs_BpHWC,
            "B pt (h ph) (w pw) C -> B h w (pt ph pw C)",
            pt=self.pt,
            ph=self.ph // self.model_downsample,
            pw=self.pw // self.model_downsample,
            C=3,
        )
        x_BhwD = self.in_proj(x_BhwD.to(self.dtype))
        x_BhwD, _ = self.blocks(x_BhwD, modulation=None)
        assert x_BhwD.dtype == self.dtype

        latents_BhwD = F.rms_norm(self.latent_proj(x_BhwD).float(), (self.latent_dim,))
        return latents_BhwD, x_BhwD
