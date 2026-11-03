import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from wddq.nn import FusedLinear, RMSNorm, mpparam


class ConvBlock(nn.Module):
    def __init__(
        self, dim: int, inner_dim: int, kernel_size: int, in_affine: bool, exnorm: bool
    ):
        assert kernel_size % 2 == 1
        super().__init__()
        self.dim = dim
        self.inner_dim = inner_dim
        self.kernel_size = kernel_size
        self.exnorm = exnorm

        self.norm = RMSNorm(dim, affine=in_affine)
        self.conv_weight = mpparam(inner_dim, dim * kernel_size * kernel_size)
        self.down_proj = FusedLinear(inner_dim, dim, zero_init=True)

    def forward(self, input_BHWC: Tensor, mod_BD: Tensor | None):
        x_BHWC = self.norm(input_BHWC)
        if mod_BD is not None:
            x_BHWC = x_BHWC * mod_BD[:, None, None, :]
        x_BHWC = F.conv2d(
            x_BHWC.movedim(-1, -3),
            self.conv_weight.type_as(input_BHWC).view(
                self.inner_dim, self.dim, self.kernel_size, self.kernel_size
            ),
            padding=self.kernel_size // 2,
        ).movedim(-3, -1)
        x_BHWC = self.down_proj(F.relu(x_BHWC).square())
        if self.exnorm:
            post_scale = x_BHWC.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
            return post_scale * (input_BHWC + x_BHWC)
        else:
            return input_BHWC + x_BHWC
