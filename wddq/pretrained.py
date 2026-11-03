"""Load the released WDDQ weights (https://huggingface.co/PLAN-Lab/WDDQ)."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from wddq.autoencoder.attention import SpatialAttentionConfig as AESpatialAttentionConfig
from wddq.autoencoder.dito import DiTo

HF_REPO = "PLAN-Lab/WDDQ"


def _subdir(weights: str | Path, name: str) -> Path:
    """`weights` is a local copy of the release (containing `name/`) or a Hub repo id."""
    if Path(weights, name).is_dir():
        return Path(weights, name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(weights), allow_patterns=[f"{name}/*"])) / name


def load_autoencoder(weights: str | Path = HF_REPO, device: torch.device | str = "cuda") -> DiTo:
    path = _subdir(weights, "autoencoder")
    cfg = json.loads((path / "config.json").read_text())
    cfg["spatial_cfg"] = AESpatialAttentionConfig.model_validate(cfg["spatial_cfg"])
    model = DiTo(**cfg)
    model.load_state_dict(load_file(path / "model.safetensors"))
    return model.requires_grad_(False).eval().to(device)


def load_world_model(weights: str | Path = HF_REPO, device: torch.device | str = "cuda"):
    """World model (EMA weights) with its autoencoder attached as `.autoencoder`."""
    from wddq.causaldiff.attention import SpatialAttentionConfig
    from wddq.causaldiff.gated_delta_net import GatedDeltaNetConfig
    from wddq.causaldiff.model import CausalDiffuser

    path = _subdir(weights, "world_model")
    cfg = json.loads((path / "config.json").read_text())
    cfg["spatial_cfg"] = SpatialAttentionConfig.model_validate(cfg["spatial_cfg"])
    cfg["temporal_cfg"] = GatedDeltaNetConfig.model_validate(cfg["temporal_cfg"])
    model = CausalDiffuser(autoencoder_run_dir=load_autoencoder(weights, device="cpu"), **cfg)

    # The file holds only the predictor and diffuser; the autoencoder is loaded above.
    state = load_file(path / "model.safetensors")
    for name in ("predictor", "diffuser"):
        prefix = f"{name}."
        getattr(model, name).load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
    if unknown := [k for k in state if not k.startswith(("predictor.", "diffuser."))]:
        raise ValueError(f"Unexpected keys in world model weights: {unknown[:5]}")
    return model.requires_grad_(False).eval().to(device)
