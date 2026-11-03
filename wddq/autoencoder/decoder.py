from typing import Literal

import einops as eo
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from wddq.nn import Embedding, FusedLinear, RMSNorm, RoPENd
from wddq.nn.blocks import MLP
from wddq.nn.embeddings import TimeEmbedding

from .attention import (
    SpatialAttentionBlock,
    SpatialAttentionConfig,
    spatial_rotations,
)
from .conv import ConvBlock
from .encoder import EncoderBlocks


class Upsample(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        in_norm: bool,
        factor: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.factor = factor

        if in_norm:
            self.norm = RMSNorm(in_dim, affine=True)
        else:
            self.norm = None
        self.proj = FusedLinear(in_dim, out_dim * factor * factor, gain=1.0)

    def forward(self, input_BHWC: Tensor):
        if self.norm is not None:
            x_BHWC = self.norm(input_BHWC)
        else:
            x_BHWC = input_BHWC
        x_BHWC = self.proj(x_BHWC)
        x_BHWC = eo.rearrange(
            x_BHWC,
            "b h w (fh fw c) -> b (h fh) (w fw) c",
            fh=self.factor,
            fw=self.factor,
        )
        return x_BHWC


class DecoderBlocks(nn.Module):
    def __init__(
        self,
        input_size_HW: tuple[int, int],
        patch_size_thw: tuple[int, int, int],
        dims: list[int],
        n_blocks: list[int],
        block_types: list[Literal["conv", "attn"]],
        conditional: bool,
        spatial_cfg: SpatialAttentionConfig,
        exnorm: bool,
    ):
        super().__init__()
        self.H, self.W = input_size_HW
        self.pt, self.ph, self.pw = patch_size_thw
        self.nh, self.nw = self.H // self.ph, self.W // self.pw
        self.dims = dims
        self.n_blocks = n_blocks
        self.block_types = block_types
        self.conditional = conditional
        self.spatial_cfg = spatial_cfg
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
        self.upsamples = nn.ModuleList()
        self.skip_lambdas = nn.ParameterList()
        for i, (dim, nb, block_type) in enumerate(zip(dims, n_blocks, block_types)):
            if i > 0:
                self.upsamples.append(Upsample(dims[i - 1], dim, in_norm=False))
                self.skip_lambdas.append(
                    nn.Parameter(1 - torch.linspace(0, 1, dim).sqrt())
                )
                self.skip_lambdas[-1]._group = "scalar"
                self.skip_lambdas[-1]._no_weight_decay = True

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
                        inner_dim=dim * 2,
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

    def precompute_caches(self, device: torch.device | str, dtype: torch.dtype):
        self.rotations = {}
        for i, rope in enumerate(self.ropes):
            if isinstance(rope, RoPENd):
                nh = self.nh * (2**i)
                nw = self.nw * (2**i)
                self.rotations[i] = spatial_rotations(
                    rope, nh=nh, nw=nw, device=device, dtype=dtype
                )
        self.device = device
        self.dtype = dtype

    def forward(
        self, x_BhwD: Tensor, skips: list[Tensor], modulation: list[Tensor] | None
    ) -> Tensor:
        assert (modulation is None) != self.conditional

        for i, level_blocks in enumerate(self.blocks):
            if i > 0:
                x_BhwD = self.upsamples[i - 1](x_BhwD)
                x_BhwD = x_BhwD.lerp(skips[-i], self.skip_lambdas[i - 1].to(self.dtype))
            mod_BD = modulation[i] if modulation is not None else None
            for block in level_blocks:  # type: ignore
                if isinstance(block, SpatialAttentionBlock):
                    x_BhwD = block(x_BhwD, mod_BD=mod_BD, rotations=self.rotations[i])
                elif self.training:
                    x_BhwD = checkpoint(block, x_BhwD, mod_BD)
                else:
                    x_BhwD = block(x_BhwD, mod_BD=mod_BD)
        assert x_BhwD.dtype == self.dtype
        return x_BhwD


class Decoder(nn.Module):
    def __init__(
        self,
        input_size_HW: tuple[int, int],
        patch_size_thw: tuple[int, int, int],
        dims: list[int],
        n_blocks: list[int],
        block_types: list[Literal["conv", "attn"]],
        cond_dim: int,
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

        self.xt_proj = FusedLinear(
            (self.ph // self.model_downsample) * (self.pw // self.model_downsample) * 6,
            dims[0],
        )
        self.xt_proj.weight._group = "low_rank"
        self.xt_proj.weight._no_weight_decay = True

        self.latent_proj = FusedLinear(latent_dim, dims[-1])
        self.latent_proj.weight._group = "low_rank"
        self.latent_proj.weight._no_weight_decay = True

        self.input_lambdas = nn.Parameter(torch.ones(dims[-1]))
        self.input_lambdas._group = "scalar"  # type: ignore
        self.input_lambdas._no_weight_decay = True  # type: ignore

        self.time_embed = TimeEmbedding(
            dim=cond_dim, n_freqs=256, min_freq=0.1, max_freq=100.0
        )
        self.index_embed = Embedding(self.pt, cond_dim)
        self.modulation = nn.Sequential(
            MLP(
                dim=cond_dim,
                mlp_dim=cond_dim * 4,
                in_affine=True,
                exnorm=exnorm,
            ),
            RMSNorm(cond_dim, affine=True),
            FusedLinear(cond_dim, sum(self.dims)),  # TODO: try zero init?
        )
        self.modulation[-1].weight._group = "low_rank"  # type: ignore

        self.down_blocks = EncoderBlocks(
            input_size_HW=input_size_HW,
            patch_size_hw=patch_size_thw[1:],
            dims=dims,
            n_blocks=n_blocks,
            block_types=block_types,
            conditional=True,
            spatial_cfg=spatial_cfg,
            exnorm=exnorm,
        )
        self.up_blocks = DecoderBlocks(
            input_size_HW=input_size_HW,
            patch_size_thw=patch_size_thw,
            dims=list(reversed(dims)),
            n_blocks=list(reversed(n_blocks)),
            block_types=list(reversed(block_types)),
            conditional=True,
            spatial_cfg=spatial_cfg,
            exnorm=exnorm,
        )

        self.out_head = nn.Sequential(
            RMSNorm(dims[0], affine=True),
            FusedLinear(
                dims[0],
                (self.ph // self.model_downsample)
                * (self.pw // self.model_downsample)
                * 3,
                zero_init=True,
            ),
        )
        self.out_head[-1].weight._group = "low_rank"  # type: ignore
        self.out_head[-1].weight._no_weight_decay = True  # type: ignore

    def precompute_caches(self, device: torch.device | str, dtype: torch.dtype):
        self.down_blocks.precompute_caches(device=device, dtype=dtype)
        self.up_blocks.precompute_caches(device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype

    def forward(
        self,
        latents_BhwD: Tensor,
        context_BHWC: Tensor,
        inputs_BHWC: Tensor,
        t_B: Tensor,
        index_B: Tensor,
    ) -> tuple[Tensor, Tensor]:
        z_BhwD = self.latent_proj(latents_BhwD.to(self.dtype))

        t_emb = self.time_embed(t_B, dtype=self.dtype)
        index_emb = self.index_embed(index_B).to(self.dtype)
        if self.training:
            modulation = checkpoint(self.modulation, t_emb + index_emb).split(
                self.dims, dim=-1
            )
        else:
            modulation = self.modulation(t_emb + index_emb).split(self.dims, dim=-1)

        x_BHWC = torch.cat([context_BHWC, inputs_BHWC], dim=-1)
        x_BhwD = eo.rearrange(
            x_BHWC,
            "B (h ph) (w pw) C -> B h w (ph pw C)",
            ph=self.ph // self.model_downsample,
            pw=self.pw // self.model_downsample,
        )
        x_BhwD = self.xt_proj(x_BhwD.to(self.dtype))
        x_BhwD, skips = self.down_blocks(x_BhwD, modulation=modulation)

        x_BhwD = x_BhwD.lerp(z_BhwD, self.input_lambdas.to(self.dtype))

        x_BhwD = self.up_blocks(
            x_BhwD, skips=skips, modulation=list(reversed(modulation))
        )
        outputs_BhwD = self.out_head(x_BhwD)
        outputs_BHWC = eo.rearrange(
            outputs_BhwD,
            "B h w (ph pw C) -> B (h ph) (w pw) C",
            ph=self.ph // self.model_downsample,
            pw=self.pw // self.model_downsample,
            C=3,
        ).float()
        return outputs_BHWC, x_BhwD
