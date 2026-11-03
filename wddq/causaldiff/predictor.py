import torch
import torch.nn as nn
from torch import Tensor

from wddq.nn import FusedLinear, RMSNorm, RoPENd
from wddq.nn.blocks import MLP

from .action_embedding import ActionChunkEmbedding
from .attention import (
    SpatialAttention,
    SpatialAttentionConfig,
    spatial_rotations,
)
from .gated_delta_net import GatedDeltaNet, GatedDeltaNetConfig, GDNState


class Predictor(nn.Module):
    def __init__(
        self,
        input_size_HWC: tuple[int, int, int],
        pt: int,
        n_action_tokens: int,
        dim: int,
        mlp_dim: int,
        encoder_depth: int,
        predictor_depth: int,
        exnorm: bool,
        spatial_cfg: SpatialAttentionConfig,
        temporal_cfg: GatedDeltaNetConfig,
    ):
        super().__init__()
        self.H, self.W, self.C = input_size_HWC
        self.pt = pt

        self.n_action_tokens = n_action_tokens
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.encoder_depth = encoder_depth
        self.predictor_depth = predictor_depth
        self.spatial_cfg = spatial_cfg
        self.temporal_cfg = temporal_cfg

        self.in_proj = FusedLinear(self.C, dim, gain=1.0)
        self.in_proj.weight._group = "low_rank"

        self.action_embed = ActionChunkEmbedding(
            pt=self.pt,
            n_action_tokens=n_action_tokens,
            dim=dim,
            mouse_n_freqs=256,
            mouse_min_freq=0.20,
            mouse_max_freq=20.0,
            mouse_symlog=True,
        )

        self.modulation = nn.Sequential(
            MLP(dim=dim, mlp_dim=mlp_dim, in_affine=True, exnorm=exnorm),
            RMSNorm(dim, affine=True),
            FusedLinear(dim, 3 * dim),
        )

        self.rope2d = RoPENd(
            n_heads=dim // spatial_cfg.head_dim,
            head_dim=spatial_cfg.head_dim,
            pos_dim=2,
            min_freq=spatial_cfg.rope_min_freq,
            max_freq=spatial_cfg.rope_max_freq,
            p_zero_freqs=spatial_cfg.rope_p_zero_freqs,
        )

        self.mask_token = nn.Parameter(torch.randn(dim) * 0.25)
        self.mask_token._group = "scalar"  # type: ignore
        self.mask_token._no_weight_decay = True  # type: ignore

        self.blocks = nn.ModuleList()
        for _ in range(encoder_depth + predictor_depth):
            block = nn.ModuleDict()
            block["spatial"] = SpatialAttention(
                input_size_hw=(self.H, self.W),
                n_registers=self.n_action_tokens,
                dim=dim,
                head_dim=spatial_cfg.head_dim,
                rope=self.rope2d,
                exnorm=exnorm,
            )
            block["temporal"] = GatedDeltaNet(
                dim=dim,
                head_dim=temporal_cfg.head_dim,
                conv_kernel_size=temporal_cfg.conv_kernel_size,
                decay_init=temporal_cfg.decay_init,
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

    def sample_keep_idx(self, n_keep: int):
        rnd = torch.rand(self.H * self.W, device=self.device)
        keep_idx = rnd.argsort()[: n_keep - self.n_action_tokens].sort().values
        keep_idx = torch.cat(
            [
                torch.arange(self.n_action_tokens, device=self.device),
                keep_idx + self.n_action_tokens,
            ],
        )
        return keep_idx

    def forward(
        self,
        context_BtHWC: Tensor,
        keybd_BTD: Tensor,
        click_BT2: Tensor,
        mouse_BT2: Tensor,
        keep_idx: Tensor | None,
        state: list[GDNState] | None,
        return_state: bool,
    ) -> tuple[Tensor, Tensor, list[GDNState] | None]:
        B, t = context_BtHWC.shape[:2]
        N = self.n_action_tokens + self.H * self.W
        assert context_BtHWC.is_floating_point()
        assert keybd_BTD.size(1) == t * self.pt
        dtype = self.dtype

        x_BtND = self.in_proj(context_BtHWC.flatten(2, 3).to(dtype))

        action_emb_BtD, action_tokens_BtND = self.action_embed(
            keybd_BTD=keybd_BTD, click_BT2=click_BT2, mouse_BT2=mouse_BT2, dtype=dtype
        )
        x_BtND = torch.cat([action_tokens_BtND, x_BtND], dim=2)

        if keep_idx is not None:
            x_BtND = x_BtND[:, :, keep_idx]
            cos, sin = self.spatial_rotations
            assert cos.shape[0] == sin.shape[0] == N
            rot = (cos[keep_idx], sin[keep_idx])
        else:
            rot = self.spatial_rotations

        return_state = return_state or (t == 1)
        spatial_mod_BtD, temporal_mod_BtD, mlp_mod_BtD = self.modulation(
            action_emb_BtD
        ).chunk(3, dim=-1)

        new_state = []
        for i, block in enumerate(self.blocks):
            if keep_idx is not None and i == self.encoder_depth:
                x_BtND = (
                    self.mask_token.to(dtype)
                    .expand(B, t, N, -1)
                    .scatter(2, keep_idx[:, None].expand(B, t, -1, self.dim), x_BtND)
                )
                rot = self.spatial_rotations

            assert isinstance(block, nn.ModuleDict)
            x_BtND = block["spatial"](x_BtND, mod_BTD=spatial_mod_BtD, rotations=rot)
            x_BtND, new_block_state = block["temporal"](
                x_BtND,
                mod_BTD=temporal_mod_BtD,
                state=None if state is None else state[i],
                return_state=return_state,
            )
            x_BtND = block["mlp"](x_BtND, mod_BTD=mlp_mod_BtD)
            if return_state:
                new_state.append(new_block_state)
        assert x_BtND.dtype == dtype

        preds_BtNC = self.out_head(x_BtND[:, :, self.n_action_tokens :]).float()
        preds_BtHWC = preds_BtNC.unflatten(2, (self.H, self.W))
        return preds_BtHWC, x_BtND, (new_state if return_state else None)
