import torch.nn as nn
from torch import Tensor

from wddq.nn import FusedLinear, ReLU2, RMSNorm


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, in_affine: bool = False, exnorm: bool = True):
        super().__init__()
        self.exnorm = exnorm

        self.in_norm = RMSNorm(dim, affine=in_affine)
        self.up_proj = FusedLinear(dim, mlp_dim)
        self.activation = ReLU2()
        self.down_proj = FusedLinear(mlp_dim, dim, zero_init=True)

    def forward(self, input_BTND: Tensor, mod_BTD: Tensor | None = None) -> Tensor:
        x_BTND = self.in_norm(input_BTND)
        if mod_BTD is not None:
            x_BTND = x_BTND * mod_BTD.unsqueeze(-2)
        x_BTND = self.up_proj(x_BTND)
        x_BTND = self.activation(x_BTND)
        x_BTND = self.down_proj(x_BTND)

        if self.exnorm:
            post_scale = x_BTND.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
            return post_scale * (input_BTND + x_BTND)
        else:
            return input_BTND + x_BTND
