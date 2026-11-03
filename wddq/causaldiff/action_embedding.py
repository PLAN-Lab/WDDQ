import einops as eo
import torch
import torch.nn as nn
from torch import Tensor

from wddq.nn import FusedLinear


class ActionChunkEmbedding(nn.Module):
    def __init__(
        self,
        pt: int,
        n_action_tokens: int,
        dim: int,
        mouse_n_freqs: int,
        mouse_min_freq: float,
        mouse_max_freq: float,
        mouse_symlog: bool,
    ):
        assert n_action_tokens % (pt * 2) == 0
        super().__init__()
        self.pt = pt
        self.n_action_tokens = n_action_tokens
        self.dim = dim
        self.mouse_symlog = mouse_symlog

        # 18 keybd + 2 mouse == 20 dim input
        self.buttons_proj = FusedLinear(20, dim)
        self.buttons_proj.weight._group = "low_rank"

        # Frequency embedding of mouse actions, with frequencies measuring position
        # along varying directions.
        phi = torch.arange(mouse_n_freqs) * 1.94161104  # pi / golden_ratio
        freqs = torch.stack((torch.cos(phi), torch.sin(phi)), dim=-1)
        freqs = freqs * (
            mouse_min_freq
            * (mouse_max_freq / mouse_min_freq)
            ** torch.linspace(0, 1, mouse_n_freqs).unsqueeze(1)
        )
        self.freqs = nn.Buffer(freqs)
        self.mouse_proj = FusedLinear(mouse_n_freqs * 2, dim)
        self.mouse_proj.weight._group = "low_rank"

        self.pool_weight_pD = nn.Parameter(torch.randn(self.pt * 2, dim))
        self.pool_weight_pD._group = "scalar"  # type: ignore
        self.action_expand_wts_npD = nn.Parameter(
            torch.randn(n_action_tokens // (pt * 2), pt * 2, dim)
        )
        self.action_expand_wts_npD._group = "scalar"  # type: ignore

    def forward(
        self,
        keybd_BTD: Tensor,
        click_BT2: Tensor,
        mouse_BT2: Tensor,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        B, T, _ = keybd_BTD.shape
        t = T // self.pt
        assert T % self.pt == 0
        assert not keybd_BTD.is_floating_point()
        assert not click_BT2.is_floating_point()
        assert mouse_BT2.is_floating_point()

        buttons_emb_BTD = torch.cat((keybd_BTD, click_BT2), dim=-1).to(dtype) - 0.5
        buttons_emb_BTD = self.buttons_proj(buttons_emb_BTD)

        mouse_BT2 = mouse_BT2.float()
        if self.mouse_symlog:
            norm_BT1 = mouse_BT2.norm(dim=-1, keepdim=True)
            mouse_BT2 = mouse_BT2 * torch.log1p(norm_BT1) / (norm_BT1 + 1e-5)
        thetas_BTD = (mouse_BT2[..., None, :] * self.freqs).sum(dim=-1)
        mouse_emb_BTD = torch.cat((thetas_BTD.cos(), thetas_BTD.sin()), dim=-1)
        mouse_emb_BTD = self.mouse_proj(mouse_emb_BTD.to(dtype))

        action_emb_BtpD = eo.rearrange(
            torch.stack([buttons_emb_BTD, mouse_emb_BTD], dim=2),
            "B (t pt) i D -> B t (pt i) D",
            pt=self.pt,
        )
        action_emb_BtD = (action_emb_BtpD * self.pool_weight_pD.to(dtype)).mean(dim=-2)
        assert action_emb_BtD.shape == (B, t, self.dim)

        action_tokens_BtND = (
            action_emb_BtpD.unsqueeze(2) * self.action_expand_wts_npD.to(dtype)
        ).flatten(2, 3)
        assert action_tokens_BtND.shape == (B, t, self.n_action_tokens, self.dim)

        return action_emb_BtD, action_tokens_BtND
