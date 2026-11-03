import torch
import torch.nn.functional as F
from torch import Tensor


def pad_symmetric(img: Tensor, padding: int | tuple[int, int, int, int]) -> Tensor:
    """Symmetric padding (repeats pixel on edge). Expects channels-last input.

    Input can have arbitrary batch dimensions. Padding is left, right, top, bottom; or
    single int for same padding on all 4
    """

    H, W, _ = img.shape[-3:]
    device = img.device

    if isinstance(padding, int):
        padding = (padding, padding, padding, padding)

    x_idx = torch.arange(-padding[0], W + padding[1], device=device) % (2 * W)
    x_idx = torch.minimum(x_idx, 2 * W - x_idx - 1)
    y_idx = torch.arange(-padding[2], H + padding[3], device=device) % (2 * H)
    y_idx = torch.minimum(y_idx, 2 * H - y_idx - 1)

    return img[..., y_idx[:, None], x_idx[None, :], :]


def gaussian_blur(img: Tensor, kernel_size: int, sigma: Tensor) -> Tensor:
    img = pad_symmetric(img, kernel_size // 2)
    img_BCHW = img.flatten(0, -4).movedim(-1, -3)
    x = torch.arange(kernel_size, device=img.device) - kernel_size // 2
    kernel1d = torch.softmax(-0.5 * (x / sigma) ** 2, dim=0)
    kernel2d = kernel1d[:, None] * kernel1d[None, :]
    img_BCHW = F.conv2d(
        img_BCHW,
        kernel2d[None, None, :, :]
        .expand(img_BCHW.shape[1], -1, -1, -1)
        .type_as(img_BCHW),
        groups=img_BCHW.shape[1],
    )
    img = img_BCHW.movedim(-3, -1).unflatten(0, img.shape[:-3])
    return img
