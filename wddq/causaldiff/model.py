from pathlib import Path

import einops as eo
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from wddq.autoencoder.dito import DiTo
from wddq.autoencoder.train import load_ckpt as load_autoencoder_ckpt

from .attention import SpatialAttentionConfig
from .diffuser import Diffuser
from .gated_delta_net import GatedDeltaNetConfig
from .predictor import Predictor


class CausalDiffuser(nn.Module):
    def __init__(
        self,
        autoencoder_run_dir: str | Path | DiTo,
        n_action_tokens: int,
        dim: int,
        mlp_dim: int,
        encoder_depth: int,
        predictor_depth: int,
        decoder_depth: int,
        exnorm: bool,
        spatial_cfg: SpatialAttentionConfig,
        temporal_cfg: GatedDeltaNetConfig,
    ):
        super().__init__()

        # A loaded DiTo (e.g. from wddq.pretrained) or a training run dir / checkpoint path
        if isinstance(autoencoder_run_dir, DiTo):
            self.autoencoder = autoencoder_run_dir
        else:
            self.autoencoder, _ = load_autoencoder_ckpt(autoencoder_run_dir, device="cpu")
        self.autoencoder.requires_grad_(False)
        self.autoencoder.eval()
        self.H = self.autoencoder.nh
        self.W = self.autoencoder.nw
        self.C = self.autoencoder.latent_dim
        self.pt = self.autoencoder.pt

        self.n_action_tokens = n_action_tokens
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.encoder_depth = encoder_depth
        self.predictor_depth = predictor_depth
        self.decoder_depth = decoder_depth
        self.exnorm = exnorm
        self.spatial_cfg = spatial_cfg
        self.temporal_cfg = temporal_cfg

        self.predictor = Predictor(
            (self.H, self.W, self.C),
            pt=self.pt,
            n_action_tokens=n_action_tokens,
            dim=dim,
            mlp_dim=mlp_dim,
            exnorm=exnorm,
            encoder_depth=encoder_depth,
            predictor_depth=predictor_depth,
            spatial_cfg=spatial_cfg,
            temporal_cfg=temporal_cfg,
        )
        self.diffuser = Diffuser(
            (self.H, self.W, self.C),
            pt=self.pt,
            n_action_tokens=n_action_tokens,
            dim=dim,
            mlp_dim=mlp_dim,
            depth=decoder_depth,
            exnorm=exnorm,
            spatial_cfg=spatial_cfg,
        )

    def precompute_caches(self, device: torch.device | str, dtype: torch.dtype):
        self.autoencoder.precompute_caches(device=device, dtype=dtype)
        self.predictor.precompute_caches(device=device, dtype=dtype)
        self.diffuser.precompute_caches(device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype

    def normalize_outputs(self, outputs_BtHWC: Tensor) -> Tensor:
        return F.rms_norm(outputs_BtHWC, (outputs_BtHWC.shape[-1],))

    def forward(
        self,
        obs_BtHWC: Tensor,
        keybd_BTD: Tensor,
        click_BT2: Tensor,
        mouse_BT2: Tensor,
        n_keep: int | None,
        context_noise_shift: float,
        pred_noise_shift: float,
        input_noise_shift: float,
        return_visuals: bool = False,
    ):
        B, T, _ = keybd_BTD.shape
        t = T // self.pt
        assert T % self.pt == 0
        assert self.dtype is not None, "Must call precompute_caches before forward."
        assert obs_BtHWC.shape == (B, t + 1, self.H, self.W, self.C), (
            f"{obs_BtHWC.shape=}, expected {(B, t + 1, self.H, self.W, self.C)}"
        )
        assert keybd_BTD.shape == (B, T, 18)
        assert click_BT2.shape == (B, T, 2)
        assert mouse_BT2.shape == (B, T, 2)
        metrics, visuals = {}, {}

        obs_BtHWC = obs_BtHWC.float()
        context_sigma_BtHW1 = torch.rand(B, t, self.H, self.W, 1, device=self.device)
        context_sigma_BtHW1 = context_sigma_BtHW1.clamp_min(
            torch.rand(B, t, 1, 1, 1, device=self.device)
        )
        context_sigma_BtHW1[:, 0] = 0.0  # Don't add noise to first observation
        context_sigma_BtHW1 = (
            context_noise_shift
            * context_sigma_BtHW1
            / (1 + (context_noise_shift - 1) * context_sigma_BtHW1)
        )
        context_BtHWC = obs_BtHWC[:, :-1].lerp(
            torch.randn_like(obs_BtHWC[:, :-1]), context_sigma_BtHW1
        )
        keep_idx = None if n_keep is None else self.predictor.sample_keep_idx(n_keep)

        preds_BtHWC, pred_x_BtND, _ = self.predictor(
            context_BtHWC=context_BtHWC,
            keybd_BTD=keybd_BTD,
            click_BT2=click_BT2,
            mouse_BT2=mouse_BT2,
            keep_idx=keep_idx,
            state=None,
            return_state=False,
        )
        pred_loss = F.mse_loss(preds_BtHWC, obs_BtHWC[:, 1:])

        t_Bt = torch.rand(B, t, device=self.device)
        t_Bt = input_noise_shift * t_Bt / (1 + (input_noise_shift - 1) * t_Bt)
        x0_BtHWC = obs_BtHWC[:, 1:]
        x1_BtHWC = torch.randn_like(x0_BtHWC)
        xt_BtHWC = x0_BtHWC.lerp(x1_BtHWC, t_Bt.view(B, t, 1, 1, 1))
        vt_BtHWC = x1_BtHWC - x0_BtHWC

        pred_sigma_BtHW1 = torch.rand(B, t, self.H, self.W, 1, device=self.device)
        pred_sigma_BtHW1 = (
            pred_noise_shift
            * pred_sigma_BtHW1
            / (1 + (pred_noise_shift - 1) * pred_sigma_BtHW1)
        )
        outputs_BtHWC, diff_x_BtND = self.diffuser(
            inputs_BtHWC=xt_BtHWC,
            preds_BtHWC=preds_BtHWC.detach().lerp(
                torch.randn_like(preds_BtHWC), pred_sigma_BtHW1
            ),
            keybd_BTD=keybd_BTD,
            click_BT2=click_BT2,
            mouse_BT2=mouse_BT2,
            t_Bt=t_Bt,
        )
        diff_loss = F.mse_loss(outputs_BtHWC, vt_BtHWC)
        loss = pred_loss + diff_loss

        with torch.no_grad():
            metrics["pred_loss"] = pred_loss.detach()
            metrics["diff_loss"] = diff_loss.detach()

            recon_BtHWC = xt_BtHWC - t_Bt.view(B, t, 1, 1, 1) * outputs_BtHWC
            metrics["recon_mse"] = F.mse_loss(recon_BtHWC, x0_BtHWC)
            metrics["pred_residual_rms"] = pred_x_BtND.pow(2).mean(dim=-1).sqrt().mean()
            metrics["diff_residual_rms"] = diff_x_BtND.pow(2).mean(dim=-1).sqrt().mean()
            metrics["context_sigma"] = context_sigma_BtHW1.mean()
            metrics["pred_sigma"] = pred_sigma_BtHW1.mean()

            if return_visuals:
                combined = torch.cat([context_BtHWC, preds_BtHWC, recon_BtHWC], dim=0)
                combined = self.autoencoder.decode(
                    self.normalize_outputs(combined),
                    solver_steps=4,
                    context_noise=0.1,
                    unnormalize=True,
                    to_uint8=True,
                )

                (
                    visuals["context"],
                    visuals["preds"],
                    visuals["recon"],
                ) = combined.chunk(3, dim=0)

                if keep_idx is not None:
                    mask = torch.zeros(
                        self.H * self.W, device=self.device, dtype=torch.bool
                    )
                    mask[keep_idx[self.n_action_tokens :] - self.n_action_tokens] = 1
                    mask = eo.repeat(
                        mask,
                        "(h w) -> (h ph) (w pw) 1",
                        h=self.H,
                        w=self.W,
                        ph=self.autoencoder.ph,
                        pw=self.autoencoder.pw,
                    )
                    mask = self.autoencoder.spatial_unpad(mask)
                    visuals["masked_context"] = visuals["context"] * mask

        return loss, metrics, visuals

    def rollout(
        self,
        start_obs_BHWC: Tensor,
        keybd_BTD: Tensor,
        click_BT2: Tensor,
        mouse_BT2: Tensor,
        solver_steps: int,
        context_noise: float,
        autoencoder_solver_steps: int = 4,
        autoencoder_context_noise: float = 0.2,
    ):
        B, T, _ = keybd_BTD.shape
        assert start_obs_BHWC.is_floating_point()
        assert start_obs_BHWC.shape[1:] == (self.H, self.W, self.C)
        assert keybd_BTD.shape == (B, T, 18)
        assert click_BT2.shape == (B, T, 2)
        assert mouse_BT2.shape == (B, T, 2)

        endpoints = torch.linspace(1.0, 0.0, solver_steps + 1, device=self.device)

        context_B1HWC = start_obs_BHWC.unsqueeze(1).float()
        context_B1HWC = context_B1HWC.lerp(
            torch.randn_like(context_B1HWC), context_noise
        )
        encoder_state = None
        keybd_BpD = torch.zeros(B, self.pt, 18, device=self.device, dtype=torch.bool)
        click_Bp2 = torch.zeros(B, self.pt, 2, device=self.device, dtype=torch.bool)
        mouse_Bp2 = torch.zeros(B, self.pt, 2, device=self.device, dtype=torch.float32)
        x1_B1HWC = torch.randn_like(context_B1HWC)

        _, ae_state = self.autoencoder.decode_streaming(
            start_obs_BHWC, solver_steps=autoencoder_solver_steps, state=None
        )
        ae_state["context_BHWC"] = ae_state["context_BHWC"].lerp(
            torch.randn_like(ae_state["context_BHWC"]), autoencoder_context_noise
        )

        rollout = []
        for t in range(T):
            ptr = t % self.pt
            keybd_BpD[:, ptr : ptr + 1] = keybd_BTD[:, t : t + 1]
            click_Bp2[:, ptr : ptr + 1] = click_BT2[:, t : t + 1]
            mouse_Bp2[:, ptr : ptr + 1] = mouse_BT2[:, t : t + 1]

            preds_B1HWC, _, new_encoder_state = self.predictor(
                context_BtHWC=context_B1HWC,
                keybd_BTD=keybd_BpD,
                click_BT2=click_Bp2,
                mouse_BT2=mouse_Bp2,
                keep_idx=None,
                state=encoder_state,
                return_state=True,
            )

            xt_B1HWC = x1_B1HWC
            for i in range(endpoints.shape[0] - 1):
                t_curr = endpoints[i]
                t_next = endpoints[i + 1]
                outputs_B1HWC, _ = self.diffuser(
                    inputs_BtHWC=xt_B1HWC,
                    preds_BtHWC=preds_B1HWC,
                    keybd_BTD=keybd_BpD,
                    click_BT2=click_Bp2,
                    mouse_BT2=mouse_Bp2,
                    t_Bt=t_curr.expand(xt_B1HWC.size(0), 1),
                )
                xt_B1HWC = xt_B1HWC + (t_next - t_curr) * outputs_B1HWC
            xt_B1HWC = self.normalize_outputs(xt_B1HWC)
            frame_BHWC, ae_state = self.autoencoder.decode_streaming(
                xt_B1HWC[:, 0],
                solver_steps=autoencoder_solver_steps,
                state=ae_state,
                unnormalize=True,
                to_uint8=True,
            )
            ae_state["context_BHWC"] = ae_state["context_BHWC"].lerp(
                torch.randn_like(ae_state["context_BHWC"]), autoencoder_context_noise
            )
            rollout.append(frame_BHWC)

            if ptr == self.pt - 1:
                context_B1HWC = xt_B1HWC
                context_B1HWC = context_B1HWC.lerp(
                    torch.randn_like(context_B1HWC), context_noise
                )
                encoder_state = new_encoder_state
                keybd_BpD.zero_()
                click_Bp2.zero_()
                mouse_Bp2.zero_()
                x1_B1HWC = torch.randn_like(context_B1HWC)

        rollout_BTHWC = torch.stack(rollout, dim=1)
        return rollout_BTHWC
