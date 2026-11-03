import torch
import torch.nn as nn
from torch import Tensor

from wddq.nn import FusedLinear


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, n_freqs: int, min_freq: float, max_freq: float):
        super().__init__()
        freqs = min_freq * (max_freq / min_freq) ** torch.linspace(0, 1, n_freqs)
        self.freqs = nn.Buffer(freqs)
        self.proj = FusedLinear(n_freqs * 2, dim)
        self.proj.weight._group = "low_rank"

    def forward(self, t: Tensor, dtype: torch.dtype) -> Tensor:
        thetas = t.float()[..., None] * self.freqs
        return self.proj(torch.cat((thetas.cos(), thetas.sin()), dim=-1).to(dtype))
