from typing import Literal, Sequence

import einops as eo
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from wddq.nn.functional import gaussian_blur, pad_symmetric

from .attention import SpatialAttentionConfig
from .decoder import Decoder
from .encoder import Encoder


class DiTo(nn.Module):
    def __init__(
        self,
        input_size_HW: tuple[int, int],
        padding_LRTB: tuple[int, int, int, int] | None,
        patch_size_thw: tuple[int, int, int],
        input_means: Sequence[float],
        input_stds: Sequence[float],
        dims: list[int],
        n_blocks: list[int],
        block_types: list[Literal["conv", "attn"]],
        cond_dim: int,
        spatial_cfg: SpatialAttentionConfig,
        exnorm: bool,
        latent_dim: int,
        flow_type: Literal["x0", "vt"],
    ):
        super().__init__()
        if padding_LRTB is None:
            padding_LRTB = (0, 0, 0, 0)
        self.H, self.W = input_size_HW
        self.pt, self.ph, self.pw = patch_size_thw
        self.padded_input_size_HW = (
            self.H + padding_LRTB[2] + padding_LRTB[3],
            self.W + padding_LRTB[0] + padding_LRTB[1],
        )
        self.nh = self.padded_input_size_HW[0] // self.ph
        self.nw = self.padded_input_size_HW[1] // self.pw
        self.padding_LRTB = padding_LRTB
        self.dims = dims
        self.n_blocks = n_blocks
        self.block_types = block_types
        self.spatial_cfg = spatial_cfg
        self.exnorm = exnorm
        self.latent_dim = latent_dim
        self.flow_type = flow_type

        assert len(dims) == len(n_blocks)
        self.n_levels = len(dims)
        self.model_downsample = 2 ** (self.n_levels - 1)

        self.input_means = nn.Buffer(torch.tensor(input_means, dtype=torch.float32))
        self.input_stds = nn.Buffer(torch.tensor(input_stds, dtype=torch.float32))
        self.latent_ema = nn.Buffer(torch.zeros(latent_dim))

        self.encoder = Encoder(
            input_size_HW=self.padded_input_size_HW,
            patch_size_thw=patch_size_thw,
            dims=dims,
            n_blocks=n_blocks,
            block_types=block_types,
            spatial_cfg=spatial_cfg,
            exnorm=exnorm,
            latent_dim=latent_dim,
        )
        self.decoder = Decoder(
            input_size_HW=self.padded_input_size_HW,
            patch_size_thw=patch_size_thw,
            dims=dims,
            n_blocks=n_blocks,
            block_types=block_types,
            cond_dim=cond_dim,
            spatial_cfg=spatial_cfg,
            exnorm=exnorm,
            latent_dim=latent_dim,
        )

        self.lpips = None

    def train(self, mode: bool = True):
        super().train(mode)
        if self.lpips is not None:
            self.lpips.eval()
        return self

    def precompute_caches(
        self, device: torch.device | str, dtype: torch.dtype, load_lpips: bool = False
    ):
        if load_lpips:
            from wddq.nn.lpips_vgg import LPIPS

            self.lpips = LPIPS(net="vgg").to(device)
            self.lpips.requires_grad_(False)
            self.lpips.eval()

        self.encoder.precompute_caches(device=device, dtype=dtype)
        self.decoder.precompute_caches(device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype

    def normalize_frames(self, frames_BTHWC: Tensor, from_uint8: bool):
        if from_uint8:
            assert frames_BTHWC.dtype == torch.uint8
            frames_BTHWC = frames_BTHWC.float().div(255.0)
        else:
            assert frames_BTHWC.is_floating_point()
        return (frames_BTHWC.float() - self.input_means) / self.input_stds

    def unnormalize_frames(self, frames_BTHWC: Tensor, to_uint8: bool):
        assert frames_BTHWC.is_floating_point()
        frames_BTHWC = frames_BTHWC * self.input_stds + self.input_means
        if to_uint8:
            frames_BTHWC = frames_BTHWC.mul(255.0).round().clamp(0, 255).byte()
        return frames_BTHWC

    def spatial_pad(self, frames_BTHWC: Tensor):
        return pad_symmetric(frames_BTHWC, self.padding_LRTB)

    def spatial_unpad(self, frames_BTHWC: Tensor):
        H, W, _ = frames_BTHWC.shape[-3:]
        pad_left, pad_right, pad_top, pad_bottom = self.padding_LRTB
        return frames_BTHWC[..., pad_top : H - pad_bottom, pad_left : W - pad_right, :]

    def encode(self, frames_BTHWC: Tensor, shift: bool, pad: bool = True):
        assert frames_BTHWC.dtype == torch.uint8 or frames_BTHWC.is_floating_point()
        B, _, H, W, C = frames_BTHWC.shape

        frames_BTHWC = self.normalize_frames(
            frames_BTHWC, from_uint8=frames_BTHWC.dtype == torch.uint8
        )

        if shift and self.pt > 1:
            # Left pad with pt - 1 copies of frame 0
            frames_BTHWC = torch.cat(
                [frames_BTHWC[:, :1].expand(B, self.pt - 1, H, W, C), frames_BTHWC],
                dim=1,
            )

        if pad:
            frames_BTHWC = self.spatial_pad(frames_BTHWC)

        frames_NpHWC = eo.rearrange(
            frames_BTHWC, "B (t pt) H W C -> (B t) pt H W C", pt=self.pt
        )
        latents_NhwD, _ = self.encoder(frames_NpHWC)
        latents_BthwD = latents_NhwD.unflatten(0, (B, frames_BTHWC.shape[1] // self.pt))
        return latents_BthwD

    def decode_streaming(
        self,
        latents_BhwD: Tensor,
        solver_steps: int,
        state: dict | None,
        start_xt_BHWC: Tensor | None = None,
        start_t: Tensor | float | None = None,
        unnormalize: bool = False,
        to_uint8: bool = False,
    ) -> tuple[Tensor, dict]:
        B = latents_BhwD.shape[0]

        if state is None:
            state = {
                "index": torch.tensor(self.pt - 1, device=self.device),
                "context_BHWC": torch.randn(B, self.H, self.W, 3, device=self.device),
            }

        endpoints = torch.linspace(1.0, 0.0, solver_steps + 1, device=self.device)
        if start_t is not None:
            endpoints = endpoints * start_t

        if start_xt_BHWC is None:
            xt_BHWC = torch.randn(B, self.H, self.W, 3, device=self.device)
        else:
            xt_BHWC = start_xt_BHWC.to(self.device, torch.float32)

        for i in range(solver_steps):
            preds_BHWC, _ = self.decoder(
                latents_BhwD=latents_BhwD,
                context_BHWC=self.spatial_pad(state["context_BHWC"]),
                inputs_BHWC=self.spatial_pad(xt_BHWC),
                t_B=endpoints[i],
                index_B=state["index"].expand(B),
            )
            if self.flow_type == "vt":
                xt_BHWC = xt_BHWC + self.spatial_unpad(preds_BHWC) * (
                    endpoints[i + 1] - endpoints[i]
                )
            else:
                xt_BHWC = xt_BHWC.lerp(
                    self.spatial_unpad(preds_BHWC), 1 - endpoints[i + 1] / endpoints[i]
                )
        new_state = {"index": (state["index"] + 1) % self.pt, "context_BHWC": xt_BHWC}
        if unnormalize:
            xt_BHWC = self.unnormalize_frames(xt_BHWC, to_uint8=to_uint8)
        return xt_BHWC, new_state

    @torch.compiler.disable()
    def decode(
        self,
        latents_BthwD: Tensor,
        solver_steps: int,
        context_noise: float = 0.0,
        unnormalize: bool = False,
        to_uint8: bool = False,
    ):
        outputs = []
        state = None
        for t in range(latents_BthwD.shape[1] * self.pt - self.pt + 1):
            output_BHWC, state = self.decode_streaming(
                latents_BhwD=latents_BthwD[:, (t + self.pt - 1) // self.pt],
                solver_steps=solver_steps,
                state=state,
                unnormalize=unnormalize,
                to_uint8=to_uint8,
            )
            state["context_BHWC"] = state["context_BHWC"].lerp(
                torch.randn_like(state["context_BHWC"]), context_noise
            )
            outputs.append(output_BHWC)
        return torch.stack(outputs, dim=1)

    def forward(
        self,
        frames_BTHWC: Tensor,
        latent_noise_range: tuple[float, float],
        latent_noise_shift: float,
        context_noise_shift: float,
        context_blur: tuple[float, float] | None,
        context_jitter: tuple[float, float],
        input_noise_shift: float,
        lpips_weight: float,
        latent_reg_weight: float,
        return_visuals: bool = False,
    ):
        assert frames_BTHWC.dtype == torch.uint8
        assert (frames_BTHWC.shape[1] - 1) % self.pt == 0
        B, T, H, W, C = frames_BTHWC.shape
        metrics = {}

        frames_BTHWC = self.normalize_frames(frames_BTHWC, from_uint8=True)

        # Left pad with pt - 1 copies of frame 0
        shifted_obs_BTHWC = torch.cat(
            [frames_BTHWC[:, :1].expand(B, self.pt - 1, H, W, C), frames_BTHWC], dim=1
        )
        shifted_obs_BTHWC = self.spatial_pad(shifted_obs_BTHWC)

        encoder_input_NpHWC = eo.rearrange(
            shifted_obs_BTHWC, "B (t pt) H W C -> (B t) pt H W C", pt=self.pt
        )
        latents_NhwD, encoder_x_NhwD = self.encoder(encoder_input_NpHWC)
        latents_BthwD = latents_NhwD.unflatten(0, (B, -1))

        def shift_sigma(sigma_Bt, shift):
            return shift * sigma_Bt / (1 + (shift - 1) * sigma_Bt)

        latent_sigma_Bt = torch.rand(latents_BthwD.shape[:2], device=self.device)
        latent_sigma_Bt = latent_noise_range[0] + latent_sigma_Bt * (
            latent_noise_range[1] - latent_noise_range[0]
        )
        latent_sigma_Bt = shift_sigma(latent_sigma_Bt, latent_noise_shift)
        noised_latents_BthwD = latents_BthwD.lerp(
            torch.randn_like(latents_BthwD), latent_sigma_Bt[:, :, None, None, None]
        )

        context_input_BTHWC = torch.cat(
            [torch.randn_like(frames_BTHWC[:, :1]), frames_BTHWC[:, :-1]], dim=1
        )

        # Blur augmentation to avoid error accumulation
        if context_blur is not None:
            context_input_BTHWC = gaussian_blur(
                context_input_BTHWC,
                kernel_size=7,
                sigma=context_blur[0]
                + torch.rand((), device=self.device)
                * (context_blur[1] - context_blur[0]),
            )

        context_sigma_BT = torch.rand(B, T, device=self.device)
        context_sigma_BT = shift_sigma(context_sigma_BT, context_noise_shift)
        # Completely noise 50% of context, used on samples for encoder training
        context_sigma_BT = torch.where(
            torch.rand(B, T, device=self.device) < 0.5, context_sigma_BT, 1.0
        )
        context_sigma_BT[:, 0] = 1.0  # Always enable encoder training on first frame
        encoder_mask_BT = context_sigma_BT > 0.999
        context_input_BTHWC = context_input_BTHWC.lerp(
            torch.randn_like(context_input_BTHWC),
            context_sigma_BT[:, :, None, None, None],
        )

        # Uniform color jitter to reduce color drift
        jitter_sigma_BT = context_jitter[0] + torch.rand(B, T, device=self.device) * (
            context_jitter[1] - context_jitter[0]
        )
        context_input_BTHWC = (
            context_input_BTHWC
            + torch.randn(B, T, 1, 1, 3, device=self.device)
            * jitter_sigma_BT[:, :, None, None, None]
        )

        t_BT = torch.rand(B, T, device=self.device)
        t_BT = shift_sigma(t_BT, input_noise_shift)
        x0_BTHWC = frames_BTHWC
        x1_BTHWC = torch.randn_like(x0_BTHWC)
        xt_BTHWC = x0_BTHWC.lerp(x1_BTHWC, t_BT[:, :, None, None, None])
        if self.flow_type == "vt":
            targets_BTHWC = x1_BTHWC - x0_BTHWC
        else:
            targets_BTHWC = x0_BTHWC

        latents_input_BThwD = eo.repeat(
            noised_latents_BthwD, "B t h w D -> B (t pt) h w D", pt=self.pt
        )[:, self.pt - 1 :]
        # Only train encoder on gradients from frames where context is fully noised.
        latents_input_BThwD = torch.where(
            encoder_mask_BT[:, :, None, None, None],
            latents_input_BThwD,
            latents_input_BThwD.detach(),
        )
        decoder_inputs = dict(
            latents_BhwD=latents_input_BThwD,
            context_BHWC=self.spatial_pad(context_input_BTHWC),
            inputs_BHWC=self.spatial_pad(xt_BTHWC),
            t_B=t_BT,
            index_B=(
                torch.arange(self.pt - 1, T + self.pt - 1, device=self.device) % self.pt
            ).expand(B, -1),
        )
        preds_NHWC, decoder_x_NhwD = self.decoder(
            **{k: v.flatten(0, 1) for k, v in decoder_inputs.items()}
        )
        preds_BTHWC = preds_NHWC.unflatten(0, (B, T))
        preds_BTHWC = self.spatial_unpad(preds_BTHWC)

        loss = F.mse_loss(preds_BTHWC, targets_BTHWC)

        if self.flow_type == "vt":
            recon_BTHWC = xt_BTHWC - t_BT[:, :, None, None, None] * preds_BTHWC
        else:
            recon_BTHWC = preds_BTHWC

        if lpips_weight > 0.0:
            assert self.lpips is not None
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                lpips = self.lpips(
                    self.unnormalize_frames(recon_BTHWC, to_uint8=False)
                    .mul(2)
                    .sub(1)
                    .movedim(-1, -3)
                    .flatten(0, 1),
                    self.unnormalize_frames(x0_BTHWC, to_uint8=False)
                    .mul(2)
                    .sub(1)
                    .movedim(-1, -3)
                    .flatten(0, 1),
                ).mean()
            metrics["lpips"] = lpips.detach()
            loss = loss + lpips_weight * lpips

        if latent_reg_weight > 0.0:
            latent_reg_loss = F.relu((self.latent_ema.clone() * latents_BthwD).mean())
            loss = loss + latent_reg_weight * latent_reg_loss
            metrics["latent_reg_loss"] = latent_reg_loss

        if self.training:
            with torch.no_grad():
                self.latent_ema.lerp_(latents_BthwD.mean(dim=(0, 1, 2, 3)), 0.01)

        with torch.no_grad():
            recon_mse = F.mse_loss(recon_BTHWC, x0_BTHWC)
            metrics["mse"] = recon_mse
            metrics["latent_ema_rms"] = self.latent_ema.square().mean().sqrt()
            if not self.training:
                metrics["decoder_lambda_mean"] = self.decoder.input_lambdas.mean()
                metrics["decoder_lambda_std"] = self.decoder.input_lambdas.std()
                metrics["encoder_residual_rms"] = (
                    encoder_x_NhwD.float().pow(2).mean(dim=-1).sqrt().mean()
                )
                metrics["decoder_residual_rms"] = (
                    decoder_x_NhwD.float().pow(2).mean(dim=-1).sqrt().mean()
                )

        visuals = {}
        if return_visuals:
            visuals["context_input"] = context_input_BTHWC.detach()
            visuals = {
                k: self.unnormalize_frames(v, to_uint8=True) for k, v in visuals.items()
            }
        return loss, metrics, visuals
