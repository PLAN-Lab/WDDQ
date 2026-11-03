import torch
import torch.nn as nn
from torch import Tensor

from wddq.nn import FusedLinear, RMSNorm, RoPENd
from wddq.nn.blocks import MLP
from wddq.nn.embeddings import TimeEmbedding

from .action_embedding import ActionChunkEmbedding
from .attention import (
    SpatialAttention,
    SpatialAttentionConfig,
    spatial_rotations,
)


class Diffuser(nn.Module):
    def __init__(
        self,
        input_size_HWC: tuple[int, int, int],
        pt: int,
        n_action_tokens: int,
        dim: int,
        mlp_dim: int,
        depth: int,
        exnorm: bool,
        spatial_cfg: SpatialAttentionConfig,
    ):
        super().__init__()
        self.H, self.W, self.C = input_size_HWC
        self.pt = pt

        self.n_action_tokens = n_action_tokens
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.depth = depth
        self.spatial_cfg = spatial_cfg

        self.in_proj = FusedLinear(self.C * 2, dim, gain=1.0)
        self.in_proj.weight._group = "low_rank"

        self.action_embed = ActionChunkEmbedding(
            pt=pt,
            n_action_tokens=n_action_tokens,
            dim=dim,
            mouse_n_freqs=256,
            mouse_min_freq=0.20,
            mouse_max_freq=20.0,
            mouse_symlog=True,
        )
        self.time_embed = TimeEmbedding(
            dim=dim, n_freqs=256, min_freq=0.1, max_freq=100.0
        )

        self.modulation = nn.Sequential(
            MLP(dim=dim, mlp_dim=mlp_dim, in_affine=True, exnorm=exnorm),
            RMSNorm(dim, affine=True),
            FusedLinear(dim, 2 * dim),
        )

        self.rope2d = RoPENd(
            n_heads=dim // spatial_cfg.head_dim,
            head_dim=spatial_cfg.head_dim,
            pos_dim=2,
            min_freq=spatial_cfg.rope_min_freq,
            max_freq=spatial_cfg.rope_max_freq,
            p_zero_freqs=spatial_cfg.rope_p_zero_freqs,
        )

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            block = nn.ModuleDict()
            block["spatial"] = SpatialAttention(
                input_size_hw=(self.H, self.W),
                n_registers=n_action_tokens,
                dim=dim,
                head_dim=spatial_cfg.head_dim,
                rope=self.rope2d,
                exnorm=exnorm,
            )
            block["mlp"] = MLP(dim=dim, mlp_dim=mlp_dim, exnorm=exnorm)
            self.blocks.append(block)

        self.out_head = nn.Sequential(
            RMSNorm(dim, affine=True),
            FusedLinear(dim, self.C, zero_init=True),
        )
        self.out_head[-1].weight._group = "low_rank"  # type: ignore

    def precompute_caches(self, device: torch.device | str, dtype: torch.dtype):
        self.spatial_rotations = spatial_rotations(
            self.rope2d,
            input_size_hw=(self.H, self.W),
            n_registers=self.n_action_tokens,
            device=device,
            dtype=dtype,
        )
        self.device = device
        self.dtype = dtype

    def forward(
        self,
        inputs_BtHWC: Tensor,
        preds_BtHWC: Tensor,
        keybd_BTD: Tensor,
        click_BT2: Tensor,
        mouse_BT2: Tensor,
        t_Bt: Tensor,
    ) -> tuple[Tensor, Tensor]:
        t = inputs_BtHWC.shape[1]
        assert keybd_BTD.size(1) == t * self.pt
        dtype = self.dtype

        x_BtND = self.in_proj(
            torch.cat([inputs_BtHWC, preds_BtHWC], dim=-1).flatten(2, 3).to(dtype)
        )

        action_emb_BtD, action_tokens_BtND = self.action_embed(
            keybd_BTD=keybd_BTD, click_BT2=click_BT2, mouse_BT2=mouse_BT2, dtype=dtype
        )
        x_BtND = torch.cat([action_tokens_BtND, x_BtND], dim=2)

        time_emb_BtD = self.time_embed(t_Bt, dtype=dtype)

        spatial_mod_BtD, mlp_mod_BtD = self.modulation(
            action_emb_BtD + time_emb_BtD
        ).chunk(2, dim=-1)

        for block in self.blocks:
            assert isinstance(block, nn.ModuleDict)
            x_BtND = block["spatial"](
                x_BtND, mod_BTD=spatial_mod_BtD, rotations=self.spatial_rotations
            )
            x_BtND = block["mlp"](x_BtND, mod_BTD=mlp_mod_BtD)

        assert x_BtND.dtype == dtype
        preds_BtNC = self.out_head(x_BtND[:, :, self.n_action_tokens :]).float()
        preds_BtHWC = preds_BtNC.unflatten(2, (self.H, self.W))
        return preds_BtHWC, x_BtND
