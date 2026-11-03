import torch
from torchvision.transforms import v2 as T


def get_dinov2_transform():
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return T.Compose(
        [
            # Note: defaults to bilinear interpolation.
            T.Resize((224, 224)),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(imagenet_mean, imagenet_std),
        ]
    )


def get_dinov2(
    variant: str = "vitb14", device: str | torch.device = "cpu"
) -> torch.nn.Module:
    assert variant in (
        "vits14",
        "vitb14",
        "vitl14",
        "vitg14",
        "vits14_reg",
        "vitb14_reg",
        "vitl14_reg",
        "vitg14_reg",
    ), f"Unknown DINOv2 variant: {variant}"

    dinov2: torch.nn.Module = torch.hub.load(
        "facebookresearch/dinov2", f"dinov2_{variant}"
    )  # pyright: ignore
    dinov2.to(device)
    dinov2.eval()
    return dinov2
