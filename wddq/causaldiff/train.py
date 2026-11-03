import copy
import logging
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Literal

import einops as eo
import numpy as np
import torch
import torch.distributed as dist
import torch.profiler
import tqdm
import wandb
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split

from wddq.causaldiff.attention import SpatialAttentionConfig
from wddq.causaldiff.dataset import LatentDataset
from wddq.causaldiff.gated_delta_net import GatedDeltaNetConfig
from wddq.causaldiff.model import CausalDiffuser
from wddq.dataset import ASSETS_PATH
from wddq.evaluation.dinov2 import get_dinov2, get_dinov2_transform
from wddq.evaluation.metrics import polynomial_mmd2
from wddq.nn.optim import setup_optimizer_param_groups
from wddq.paths import DATA_DIR, RUNS_DIR
from wddq.utils import Metrics, parse_config

metrics = Metrics(use_wandb=False, enabled=False, use_cuda_events=True)
tqdm_kwargs = {"ncols": 88, "mininterval": 3.0, "smoothing": 1.0}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    run_name: str | None = None
    runs_dir: str | None = str(RUNS_DIR / "causaldiff")
    n_steps: int = 200_000
    # Latents written by autoencoder/scripts/preencode.py; one directory per version.
    latent_dirs: list[str] = [
        str(DATA_DIR / "latents/c08"),
        str(DATA_DIR / "latents/c10"),
    ]
    micro_batch_size: int = 1
    num_loader_workers: int = 4
    # We run validation (incl. visuals, checkpoint) when (t + 1) is in early_valid_steps
    # and for (t + 1) % valid_every == 0 for t > max(early_valid_steps).
    early_valid_steps: list[int] = [100, 1000, 5000]
    valid_every: int = 10_000
    valid_size: int = 1024
    n_visuals: int = 8
    # visual_keys: list[str] = ["masked_context", "preds", "recon", "rollout"]
    visual_keys: list[str] = ["context", "preds", "recon", "rollout"]
    max_visual_len: int = 64
    rollout_visual_len: int = 64
    rollout_bsz: int = 1
    do_kdd_eval: bool = True
    kdd_eval_rollouts: int = 128
    kdd_eval_ts: list[int] = [1, 4, 8]
    kdd_solver_steps: int = 8

    # Autoencoder run directory or checkpoint path; must be the same autoencoder used to
    # pre-encode latent_dirs. Required.
    autoencoder_run_dir: str | None = None
    n_action_tokens: int = 16
    dim: int = 1024
    mlp_dim: int = 4096
    encoder_depth: int = 24
    predictor_depth: int = 4
    decoder_depth: int = 16
    exnorm: bool = True
    spatial_cfg: SpatialAttentionConfig = SpatialAttentionConfig(
        head_dim=64, rope_min_freq=0.20, rope_max_freq=20.0, rope_p_zero_freqs=0.25
    )
    temporal_cfg: GatedDeltaNetConfig = GatedDeltaNetConfig(
        head_dim=128, conv_kernel_size=4, decay_init=(0.6, 0.999)
    )
    n_keep: int | None = 128
    context_noise_shift: float = 0.1
    pred_noise_shift: float = 0.1
    input_noise_shift: float = 1.0

    optimizer: Literal["muon", "normuon"] = "normuon"
    muon_lr: float = 0.001
    embed_lr: float = 0.001
    scalar_lr: float = 0.001
    low_rank_lr: float = 0.0001
    # Optimizer weight_decay is set to (current_lr / initial_lr) * decoupled_wd /
    # initial_lr. For noise-dominated (e.g. matrix) parameters, this makes asymptotic
    # parameter RMS proportional to initial_lr / sqrt(decoupled_wd) / sqrt(in_dim) for
    # muon or initial_lr / sqrt(decoupled_wd) for adamw or moonlight.
    decoupled_wd: float = 1e-5
    betas: tuple[float, float] = (0.95, 0.99)
    lr_cooldown_start: int | None = 100_000
    lr_cooldown_ratio: float = 0.0
    ema_update_every: int | None = 100
    ema_update_lerp: float = 0.01

    compile_mode: str | None = "default"
    dtype: str = "bfloat16"
    use_wandb: bool = True
    seed: int = 1

    profile: bool = False
    profile_dir: str | None = "logs/profile/"
    profile_record_shapes: bool = False
    profile_with_stack: bool = False


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.autoencoder_run_dir is None:
            raise ValueError(
                "autoencoder_run_dir must be set to the autoencoder run dir or checkpoint path"
            )
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s][%(name)s:%(levelname)s] %(message)s",
        )

        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.is_main_process = self.rank == 0
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.is_distributed = self.world_size > 1
        self.device = torch.device("cuda", self.local_rank)

        self.global_batch_size = self.world_size * self.cfg.micro_batch_size
        self.profiler: torch.profiler.profile | None = None

        metrics.enabled = self.is_main_process
        torch.cuda.set_device(self.device)
        local_seed = 0x30005 * cfg.seed + self.rank
        random.seed(local_seed)
        torch.manual_seed(local_seed)
        torch.cuda.manual_seed(local_seed)

        if self.is_distributed:
            dist.init_process_group(backend="nccl", device_id=self.device)
            logging.info(
                f"running distributed: rank={self.rank}, local_rank={self.local_rank}, world_size={self.world_size}"
            )
        else:
            assert self.rank == self.local_rank == 0
            logging.info("running non-distributed.")

        logging.getLogger().setLevel(logging.INFO if self.is_main_process else logging.WARNING)
        logging.info("Config: " + cfg.model_dump_json(indent=4))

        if cfg.runs_dir is not None:
            run_base_dir = Path(cfg.runs_dir)
        else:
            run_base_dir = Path(__file__).parent / "runs"
        run_base_dir.mkdir(parents=True, exist_ok=True)
        if cfg.use_wandb:
            if self.is_main_process:
                wandb.init(
                    project="wddq",
                    name=cfg.run_name,
                    dir=run_base_dir,
                    config=cfg.model_dump(),
                    group="causaldiff",
                    resume="never",
                )
                metrics.use_wandb = True
                assert wandb.run is not None
                self.run_dir = Path(wandb.run.dir)
            if self.is_distributed:
                obj = [str(self.run_dir) if self.is_main_process else None]
                dist.broadcast_object_list(obj, src=0)
                if not self.is_main_process:
                    assert obj[0] is not None
                    self.run_dir = Path(obj[0])
        else:
            self.run_dir = run_base_dir / "local"
        logging.info(f"[rank{self.rank}] run_dir: {self.run_dir}")

        if self.is_main_process:
            self.run_dir.mkdir(exist_ok=True)

        if self.is_main_process:
            try:
                commit_hash = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                diff = subprocess.check_output(["git", "diff", "HEAD"], text=True).strip()
                logging.info(f"git commit hash: {commit_hash}")
                logging.info(f"git diff:\n{diff}")
            except (subprocess.CalledProcessError, FileNotFoundError):
                logging.info("not running from a git repository, skipping git info")
            hostname = subprocess.check_output(["hostname"], text=True).strip()
            nvidia_smi = subprocess.check_output(["nvidia-smi"], text=True).strip()
            logging.info(f"running on host: {hostname}")
            logging.info(f"nvidia-smi:\n{nvidia_smi}")

        self.dtype = dict(bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32)[
            cfg.dtype
        ]

        self.dataset = LatentDataset(
            latent_dirs=cfg.latent_dirs,  # type: ignore
            data_dir=DATA_DIR,
            rank=self.rank,
            world_size=self.world_size,
        )
        self.train_dataset, self.valid_dataset = random_split(
            self.dataset,
            [
                len(self.dataset) - cfg.valid_size // self.world_size,
                cfg.valid_size // self.world_size,
            ],
        )
        logging.info(
            f"{len(self.dataset)=:,}, {len(self.train_dataset)=:,}, {len(self.valid_dataset)=:,}"
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.micro_batch_size,
            shuffle=True,
            num_workers=cfg.num_loader_workers,
            pin_memory=True,
            drop_last=True,
        )
        self.valid_loader = DataLoader(
            self.valid_dataset,
            batch_size=cfg.micro_batch_size,
            shuffle=False,
            num_workers=cfg.num_loader_workers,
            pin_memory=True,
            drop_last=True,
        )

        logging.info(f"{len(self.train_loader)=:,}")
        self.loader_iter = iter(self.train_loader)

        model = CausalDiffuser(
            autoencoder_run_dir=cfg.autoencoder_run_dir,
            n_action_tokens=cfg.n_action_tokens,
            dim=cfg.dim,
            mlp_dim=cfg.mlp_dim,
            encoder_depth=cfg.encoder_depth,
            predictor_depth=cfg.predictor_depth,
            decoder_depth=cfg.decoder_depth,
            exnorm=cfg.exnorm,
            spatial_cfg=cfg.spatial_cfg,
            temporal_cfg=cfg.temporal_cfg,
        ).to(self.device)
        model.precompute_caches(device=self.device, dtype=self.dtype)

        self.raw_model = model
        if cfg.compile_mode is not None:
            model.compile(mode=cfg.compile_mode, dynamic=False)
        if self.is_distributed:
            model = DDP(model, device_ids=[self.local_rank], output_device=self.local_rank)
        self.model = model

        if self.cfg.ema_update_every is not None and self.is_main_process:
            self.ema_model = copy.deepcopy(self.raw_model)

        self.optimizer = setup_optimizer_param_groups(
            model,
            algorithm=cfg.optimizer,
            muon_lr=cfg.muon_lr,
            embed_lr=cfg.embed_lr,
            scalar_lr=cfg.scalar_lr,
            low_rank_lr=cfg.low_rank_lr,
            decoupled_wd=cfg.decoupled_wd,
            betas=cfg.betas,
        )

        if self.cfg.profile and self.is_main_process:
            profile_dir = (
                Path(self.cfg.profile_dir)
                if self.cfg.profile_dir is not None
                else (self.run_dir / "profiler")
            )
            profile_dir.mkdir(parents=True, exist_ok=True)

            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)

            profile_schedule = torch.profiler.schedule(wait=2, warmup=2, active=3, repeat=1)

            self.profiler = torch.profiler.profile(
                activities=activities,
                schedule=profile_schedule,
                on_trace_ready=torch.profiler.tensorboard_trace_handler(
                    str(profile_dir), worker_name=f"rank{self.rank}"
                ),
                record_shapes=self.cfg.profile_record_shapes,
                profile_memory=True,
                with_stack=self.cfg.profile_with_stack,
            )
            self.profiler.start()
            logging.info(f"Profiler enabled. Writing traces to {profile_dir}")

        if self.cfg.do_kdd_eval:
            self.dino = get_dinov2("vitb14", device=self.device)
            self.dino_transform = get_dinov2_transform()
            for param in self.dino.parameters():
                param.requires_grad_(False)

            real_frames_BHWC = np.load(ASSETS_PATH / "ref_batch_2048.npy")
            dino_input_BCHW = torch.tensor(real_frames_BHWC).movedim(-1, -3).to(self.device)
            all_dino_feats = []
            for i in tqdm.trange(
                0,
                dino_input_BCHW.size(0),
                64,
                desc="Precomputing real DINO feats",
                **tqdm_kwargs,
            ):
                dino_feats = self.dino(self.dino_transform(dino_input_BCHW[i : i + 64])).float()
                all_dino_feats.append(dino_feats)
            all_dino_feats = torch.cat(all_dino_feats, dim=0)
            self.real_dino_feats_BD = all_dino_feats.cpu().numpy()

        self.step = 0
        self.epoch = 0
        metrics.context = "train_"

    def run(self):
        pbar = tqdm.tqdm(total=self.cfg.n_steps, desc=f"train (rank={self.rank})", **tqdm_kwargs)
        if self.step > 0:
            pbar.update(self.step)
        while self.step < self.cfg.n_steps:
            if self.cfg.lr_cooldown_start is not None and self.step > self.cfg.lr_cooldown_start:
                cooldown_frac = (self.step - self.cfg.lr_cooldown_start) / (
                    self.cfg.n_steps - self.cfg.lr_cooldown_start
                )
                relative_lr = 1.0 - cooldown_frac * (1.0 - self.cfg.lr_cooldown_ratio)
                for group in self.optimizer.param_groups:
                    group["lr"] = group["initial_lr"] * relative_lr
                    group["weight_decay"] = group["initial_wd"] * relative_lr
            else:
                relative_lr = 1.0

            metrics.push(relative_lr=relative_lr)

            self.train_step()

            if (
                self.cfg.ema_update_every is not None
                and self.is_main_process
                and (self.step + 1) % self.cfg.ema_update_every == 0
            ):
                with torch.no_grad():
                    for cur_param, ema_param in zip(
                        self.raw_model.parameters(), self.ema_model.parameters()
                    ):
                        ema_param.lerp_(cur_param, self.cfg.ema_update_lerp)
                    for cur_buf, ema_buf in zip(self.raw_model.buffers(), self.ema_model.buffers()):
                        ema_buf.copy_(cur_buf)

            if ((self.step + 1) in self.cfg.early_valid_steps) or (
                (
                    len(self.cfg.early_valid_steps) == 0
                    or (self.step + 1) > max(self.cfg.early_valid_steps)
                )
                and (self.step + 1) % self.cfg.valid_every == 0
            ):
                self.valid_epoch()
            metrics.commit(_step=self.step + 1)

            self.step += 1
            pbar.update(1)
            if self.profiler is not None:
                self.profiler.step()

    def train_step(self):
        metrics.tick("load_batch")
        try:
            batch = next(self.loader_iter)
        except StopIteration:
            self.epoch += 1
            self.loader_iter = iter(self.train_loader)
            if len(self.train_loader) >= 1000:
                logging.info(f"starting epoch {self.epoch}")
            batch = next(self.loader_iter)

        obs_BtHWC, keybd_BTD, click_BT2, mouse_BT2 = map(
            lambda x: x.to(self.device, non_blocking=True), batch
        )
        metrics.tick("forward")
        loss, batch_metrics, _ = self.model(
            obs_BtHWC,
            keybd_BTD,
            click_BT2,
            mouse_BT2,
            n_keep=self.cfg.n_keep,
            context_noise_shift=self.cfg.context_noise_shift,
            pred_noise_shift=self.cfg.pred_noise_shift,
            input_noise_shift=self.cfg.input_noise_shift,
        )
        metrics.push(loss=loss, **batch_metrics)

        metrics.tick("backward")
        loss.backward()

        metrics.tick("optim")
        self.optimizer.step()
        self.optimizer.zero_grad()

        metrics.tick(None)

    @torch.no_grad()
    def valid_epoch(self):
        self.model.eval()
        self.raw_model.eval()
        metrics.context = "valid_"

        self.save_checkpoint()

        visuals = defaultdict(list)
        rollout_visual_inputs = defaultdict(list)
        rollout_eval_inputs = defaultdict(list)
        fake_dino_inputs = []
        for i, batch in enumerate(
            tqdm.tqdm(self.valid_loader, desc=f"valid (rank={self.rank})", **tqdm_kwargs)
        ):
            # Shorten early validation epochs
            if self.step <= 100 and i >= 128:
                break

            obs_BtHWC, keybd_BTD, click_BT2, mouse_BT2 = map(
                lambda x: x.to(self.device, non_blocking=True), batch
            )

            return_visuals = i * self.global_batch_size < self.cfg.n_visuals
            loss, batch_metrics, batch_visuals = self.model(
                obs_BtHWC,
                keybd_BTD,
                click_BT2,
                mouse_BT2,
                n_keep=self.cfg.n_keep,
                context_noise_shift=self.cfg.context_noise_shift,
                pred_noise_shift=self.cfg.pred_noise_shift,
                input_noise_shift=self.cfg.input_noise_shift,
                return_visuals=return_visuals,
            )

            if self.is_distributed:
                global_loss = loss.clone()
                dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
                loss = global_loss / self.world_size
                for k in list(batch_metrics.keys()):
                    v = batch_metrics[k]
                    global_v = v.clone()
                    dist.all_reduce(global_v, op=dist.ReduceOp.SUM)
                    batch_metrics[k] = global_v / self.world_size

            metrics.push(loss=loss, **batch_metrics)

            if return_visuals:
                for k, v in batch_visuals.items():
                    visuals[k].append(v[:, : self.cfg.max_visual_len].clone())

                if "rollout" in self.cfg.visual_keys:
                    new_rollout_visual_inputs = {
                        "start_obs_BHWC": obs_BtHWC[:, 0],
                        "keybd_BTD": keybd_BTD[:, : self.cfg.rollout_visual_len],
                        "click_BT2": click_BT2[:, : self.cfg.rollout_visual_len],
                        "mouse_BT2": mouse_BT2[:, : self.cfg.rollout_visual_len],
                    }
                    for k, v in new_rollout_visual_inputs.items():
                        rollout_visual_inputs[k].append(v.clone())

            if self.cfg.do_kdd_eval and i * self.global_batch_size < self.cfg.kdd_eval_rollouts:
                new_rollout_eval_inputs = {
                    "start_obs_BHWC": obs_BtHWC[:, 0],
                    "keybd_BTD": keybd_BTD[:, : max(self.cfg.kdd_eval_ts)],
                    "click_BT2": click_BT2[:, : max(self.cfg.kdd_eval_ts)],
                    "mouse_BT2": mouse_BT2[:, : max(self.cfg.kdd_eval_ts)],
                }
                for k, v in new_rollout_eval_inputs.items():
                    rollout_eval_inputs[k].append(v.clone())

            if self.cfg.do_kdd_eval and (
                len(rollout_eval_inputs["keybd_BTD"]) * self.cfg.micro_batch_size
                >= self.cfg.rollout_bsz
            ):
                eval_rollouts_BTHWC = self.sample_rollouts(
                    **{k: torch.cat(v, dim=0) for k, v in rollout_eval_inputs.items()},
                    verbose=False,
                )
                rollout_eval_inputs.clear()

                dino_inputs_BCHW = eo.rearrange(
                    eval_rollouts_BTHWC[:, [t - 1 for t in self.cfg.kdd_eval_ts]],
                    "B T H W C -> (B T) C H W",
                    T=len(self.cfg.kdd_eval_ts),
                    C=3,
                )
                dino_inputs_BCHW = self.dino_transform(dino_inputs_BCHW)
                fake_dino_inputs.append(dino_inputs_BCHW.cpu())

        if rollout_visual_inputs:
            visuals["rollout"] = self.sample_rollouts(
                **{k: torch.cat(v, dim=0) for k, v in rollout_visual_inputs.items()},
                verbose=True,
            )

        if self.cfg.do_kdd_eval and len(rollout_eval_inputs["keybd_BTD"]) > 0:
            eval_rollouts_BTHWC = self.sample_rollouts(
                **{k: torch.cat(v, dim=0) for k, v in rollout_eval_inputs.items()},
                verbose=False,
            )
            dino_inputs_BCHW = eo.rearrange(
                eval_rollouts_BTHWC[:, [t - 1 for t in self.cfg.kdd_eval_ts]],
                "B T H W C -> (B T) C H W",
                T=len(self.cfg.kdd_eval_ts),
                C=3,
            )
            dino_inputs_BCHW = self.dino_transform(dino_inputs_BCHW)
            fake_dino_inputs.append(dino_inputs_BCHW.cpu())

        visuals = {
            k: v if isinstance(v, Tensor) else torch.cat(v, dim=0) for k, v in visuals.items()
        }

        if self.cfg.do_kdd_eval:
            assert len(fake_dino_inputs) > 0

            fake_dino_inputs = torch.cat(fake_dino_inputs, dim=0)
            fake_dino_feats = []
            for i in range(0, fake_dino_inputs.shape[0], 64):
                fake_dino_feats.append(self.dino(fake_dino_inputs[i : i + 64].to(self.device)))
            fake_dino_feats = torch.cat(fake_dino_feats, dim=0).float()
            fake_dino_feats = eo.rearrange(
                fake_dino_feats, "(B T) D -> B T D", T=len(self.cfg.kdd_eval_ts)
            )

        if self.is_distributed:

            def gather(tensor: Tensor) -> Tensor:
                gathered_shape = (self.world_size, *tensor.shape)
                gathered_tensor = tensor.new_zeros(gathered_shape)
                dist.all_gather_into_tensor(gathered_tensor, tensor)
                return gathered_tensor.flatten(0, 1)

            visuals = {k: gather(v) for k, v in visuals.items()}
            if self.cfg.do_kdd_eval:
                fake_dino_feats = gather(fake_dino_feats)

        if self.cfg.do_kdd_eval and self.is_main_process:
            fake_dino_feats = fake_dino_feats.cpu().numpy()
            for i in range(len(self.cfg.kdd_eval_ts)):
                kdd = polynomial_mmd2(
                    self.real_dino_feats_BD, fake_dino_feats[:, i], n_subsets=100
                ).mean()
                metrics.push(**{f"kdd_{self.cfg.kdd_eval_ts[i]}": kdd})

        if self.cfg.use_wandb and self.is_main_process:

            def pad_or_truncate(visual: Tensor) -> Tensor:
                if visual.size(1) >= self.cfg.max_visual_len:
                    return visual[:, : self.cfg.max_visual_len]

                pad_shape = (
                    visual.size(0),
                    self.cfg.max_visual_len - visual.size(1),
                    *visual.shape[2:],
                )
                return torch.cat([visual, visual.new_zeros(pad_shape)], dim=1)

            combined = torch.stack(
                [pad_or_truncate(visuals[k]) for k in self.cfg.visual_keys], dim=2
            )
            combined = eo.rearrange(
                combined.cpu().numpy(),
                "B T i H W C -> B T C H (i W)",
                i=len(self.cfg.visual_keys),
                C=3,
            )
            wandb.log(
                {
                    f"visuals_{b}": wandb.Video(combined[b], fps=20, format="mp4")
                    for b in range(self.cfg.n_visuals)
                },
                commit=False,
            )

        self.model.train()
        self.raw_model.train()
        metrics.context = "train_"

    def sample_rollouts(
        self,
        start_obs_BHWC: Tensor,
        keybd_BTD: Tensor,
        click_BT2: Tensor,
        mouse_BT2: Tensor,
        verbose: bool = False,
    ):
        B, _, _ = keybd_BTD.shape

        rollouts = []
        for i in (
            (tqdm.trange(0, B, self.cfg.rollout_bsz, desc="rollout", **tqdm_kwargs))
            if verbose
            else range(0, B, self.cfg.rollout_bsz)
        ):
            b_idx = slice(i, i + self.cfg.rollout_bsz)
            rollout_BTHWC = self.raw_model.rollout(
                start_obs_BHWC=start_obs_BHWC[b_idx],
                keybd_BTD=keybd_BTD[b_idx],
                click_BT2=click_BT2[b_idx],
                mouse_BT2=mouse_BT2[b_idx],
                solver_steps=self.cfg.kdd_solver_steps,
                context_noise=0.2,
            )
            rollouts.append(rollout_BTHWC)

        return torch.cat(rollouts, dim=0)

    def save_checkpoint(self):
        if not self.is_main_process:
            return

        ckpt = dict(
            step=self.step + 1,
            epoch=self.epoch,
            cfg=self.cfg.model_dump(),
            model=self.raw_model.state_dict(),
        )
        if self.cfg.ema_update_every is not None:
            ckpt["ema_model"] = self.ema_model.state_dict()
        ckpt_path = self.run_dir / "checkpoint.pt.new"

        # Save then replace to avoid writing partial checkpoints
        torch.save(ckpt, ckpt_path)
        final_path = ckpt_path.with_suffix("")
        ckpt_path.replace(final_path)


def load_ckpt(
    path: Path | str,
    device: torch.device | str = "cuda",
    load_ema: bool = False,
    verbose: bool = False,
) -> tuple[CausalDiffuser, Config]:
    path = Path(path)

    if path.is_dir():
        if (path / "files/checkpoint.pt").is_file():
            ckpt_path = path / "files/checkpoint.pt"
        else:
            ckpt_path = path / "checkpoint.pt"
    else:
        ckpt_path = path
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"{ckpt_path=}")

    if verbose:
        print(f"Loading model from {ckpt_path=}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if load_ema:
        if "ema_model" not in ckpt:
            raise ValueError(f"EMA model not found in checkpoint at {ckpt_path}")
        state_dict = ckpt["ema_model"]
    else:
        state_dict = ckpt["model"]

    if "latents_dir" in ckpt["cfg"]:
        del ckpt["cfg"]["latents_dir"]

    cfg = Config.model_validate(ckpt["cfg"])
    assert cfg.autoencoder_run_dir is not None
    model = CausalDiffuser(
        autoencoder_run_dir=cfg.autoencoder_run_dir,
        n_action_tokens=cfg.n_action_tokens,
        dim=cfg.dim,
        mlp_dim=cfg.mlp_dim,
        encoder_depth=cfg.encoder_depth,
        predictor_depth=cfg.predictor_depth,
        decoder_depth=cfg.decoder_depth,
        exnorm=cfg.exnorm,
        spatial_cfg=cfg.spatial_cfg,
        temporal_cfg=cfg.temporal_cfg,
    ).to(device)

    model.load_state_dict(state_dict)
    model.to(device)
    return model, cfg


@parse_config
def main(cfg: Config):
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)

    trainer = None
    try:
        trainer = Trainer(cfg)
        trainer.run()
    finally:
        if trainer is not None and hasattr(trainer, "profiler") and trainer.profiler is not None:
            trainer.profiler.stop()
            trainer.profiler = None
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
