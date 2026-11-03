import logging
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Literal

import einops as eo
import torch
import torch.distributed as dist
import torch.profiler
import tqdm
import wandb
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split

from wddq.autoencoder.attention import SpatialAttentionConfig
from wddq.autoencoder.dataset import FrameDataset
from wddq.autoencoder.dito import DiTo
from wddq.nn.optim import setup_optimizer_param_groups
from wddq.paths import DATA_DIR, RUNS_DIR
from wddq.utils import Metrics, parse_config

metrics = Metrics(use_wandb=False, enabled=False, use_cuda_events=True)
tqdm_kwargs = {"ncols": 88, "mininterval": 3.0, "smoothing": 1.0}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    run_name: str | None = None
    runs_dir: str | None = str(RUNS_DIR / "autoencoder")
    n_steps: int = 100_000
    micro_batch_size: int = 4
    seq_len: int = 16
    num_loader_workers: int = 4
    early_valid_steps: list[int] = [100, 1000]
    valid_every: int = 5000
    valid_size: int = 1024
    n_visuals: int = 16
    visual_keys: list[str] = ["input", "recon"]
    visual_solver_steps: int = 8
    visual_context_noise: float = 0.1

    input_size_HW: tuple[int, int] = (360, 640)
    patch_size_thw: tuple[int, int, int] = (4, 32, 32)
    padding_LRTB: tuple[int, int, int, int] = (0, 0, 12, 12)
    input_means: tuple[float, float, float] = (0.1875, 0.1947, 0.1528)
    input_stds: tuple[float, float, float] = (0.5, 0.5, 0.5)
    dims: list[int] = [384, 512, 768, 1024]
    n_blocks: list[int] = [2, 2, 2, 2]
    block_types: list[Literal["conv", "attn"]] = ["conv", "attn", "attn", "attn"]
    cond_dim: int = 1024
    spatial_cfg: SpatialAttentionConfig = SpatialAttentionConfig(
        head_dim=64,
        dwconv=True,
        rope_min_freq=0.20,
        rope_max_freq=20.0,
        rope_p_zero_freqs=0.125,
        rope_scale_with_resolution=False,
        mlp_expand=2,
    )
    exnorm: bool = True
    latent_dim: int = 32  #
    flow_type: Literal["x0", "vt"] = "x0"
    latent_noise_range: tuple[float, float] = (0.0, 1.0)
    latent_noise_shift: float = 0.1
    context_noise_shift: float = 1.0
    context_blur: tuple[float, float] | None = (0.1, 2.0)
    context_jitter: tuple[float, float] = (0.0, 0.2)
    input_noise_shift: float = 3.0
    lpips_weight: float = 0.05
    latent_reg_weight: float = 0.001

    optimizer: Literal["muon", "normuon"] = "normuon"
    muon_lr: float = 0.001
    embed_lr: float = 0.001
    scalar_lr: float = 0.001
    low_rank_lr: float = 0.0001
    decoupled_wd: float = 1e-5
    betas: tuple[float, float] = (0.95, 0.99)
    lr_cooldown_start: int | None = 50_000
    lr_cooldown_ratio: float = 0.0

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

        logging.getLogger().setLevel(
            logging.INFO if self.is_main_process else logging.WARNING
        )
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
                    group="autoencoder",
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

        self.dtype = dict(
            bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32
        )[cfg.dtype]

        self.dataset = FrameDataset(
            data_dir=DATA_DIR,
            versions=["c08", "c10"],
            seq_len=cfg.seq_len - cfg.patch_size_thw[0],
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
        logging.info("Dataset and dataloader lengths:")
        logging.info(
            f"{len(self.dataset)=:,}, {len(self.train_dataset)=:,}, "
            f"{len(self.valid_dataset)=:,}, {len(self.train_loader)=:,}, "
            f"{len(self.valid_loader)=:,}"
        )
        self.loader_iter = iter(self.train_loader)

        model = DiTo(
            input_size_HW=cfg.input_size_HW,
            patch_size_thw=cfg.patch_size_thw,
            padding_LRTB=cfg.padding_LRTB,
            input_means=cfg.input_means,
            input_stds=cfg.input_stds,
            dims=cfg.dims,
            n_blocks=cfg.n_blocks,
            block_types=cfg.block_types,
            cond_dim=cfg.cond_dim,
            spatial_cfg=cfg.spatial_cfg,
            exnorm=cfg.exnorm,
            latent_dim=cfg.latent_dim,
            flow_type=cfg.flow_type,
        ).to(self.device)
        model.precompute_caches(
            device=self.device, dtype=self.dtype, load_lpips=cfg.lpips_weight > 0.0
        )
        self.raw_model = model
        if cfg.compile_mode is not None:
            model.compile(mode=cfg.compile_mode, dynamic=False)
        if self.is_distributed:
            model = DDP(
                model, device_ids=[self.local_rank], output_device=self.local_rank
            )
        self.model = model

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

            profile_schedule = torch.profiler.schedule(
                wait=2, warmup=2, active=3, repeat=1
            )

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

        self.step = 0
        self.epoch = 0
        metrics.context = "train_"

    def run(self):
        pbar = tqdm.tqdm(
            total=self.cfg.n_steps, desc=f"train (rank={self.rank})", **tqdm_kwargs
        )
        if self.step > 0:
            pbar.update(self.step)
        while self.step < self.cfg.n_steps:
            if (
                self.cfg.lr_cooldown_start is not None
                and self.step > self.cfg.lr_cooldown_start
            ):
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
            frames_BTHWC = next(self.loader_iter)
        except StopIteration:
            self.epoch += 1
            self.loader_iter = iter(self.train_loader)
            if len(self.train_loader) >= 1000:
                logging.info(f"starting epoch {self.epoch}")
            frames_BTHWC = next(self.loader_iter)

        frames_BTHWC = frames_BTHWC.to(self.device, non_blocking=True)

        metrics.tick("forward")
        loss, batch_metrics, _ = self.model(
            frames_BTHWC,
            latent_noise_range=self.cfg.latent_noise_range,
            latent_noise_shift=self.cfg.latent_noise_shift,
            context_noise_shift=self.cfg.context_noise_shift,
            context_blur=self.cfg.context_blur,
            context_jitter=self.cfg.context_jitter,
            input_noise_shift=self.cfg.input_noise_shift,
            lpips_weight=self.cfg.lpips_weight,
            latent_reg_weight=self.cfg.latent_reg_weight,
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
        for i, frames_BTHWC in enumerate(
            tqdm.tqdm(
                self.valid_loader, desc=f"valid (rank={self.rank})", **tqdm_kwargs
            )
        ):
            frames_BTHWC = frames_BTHWC.to(self.device, non_blocking=True)

            loss, batch_metrics, batch_visuals = self.model(
                frames_BTHWC,
                latent_noise_range=self.cfg.latent_noise_range,
                latent_noise_shift=self.cfg.latent_noise_shift,
                context_noise_shift=self.cfg.context_noise_shift,
                context_blur=self.cfg.context_blur,
                context_jitter=self.cfg.context_jitter,
                input_noise_shift=self.cfg.input_noise_shift,
                lpips_weight=self.cfg.lpips_weight,
                latent_reg_weight=self.cfg.latent_reg_weight,
                return_visuals=True,
            )

            if i * self.global_batch_size < self.cfg.n_visuals:
                latents_BthwD = self.raw_model.encode(frames_BTHWC, shift=True)
                recon_BTHWC = self.raw_model.decode(
                    latents_BthwD,
                    solver_steps=self.cfg.visual_solver_steps,
                    context_noise=self.cfg.visual_context_noise,
                    unnormalize=True,
                    to_uint8=True,
                )
                visuals["input"].append(frames_BTHWC)
                visuals["recon"].append(recon_BTHWC)
                for k, v in batch_visuals.items():
                    visuals[k].append(v)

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

        visuals = {k: torch.cat(v, dim=0) for k, v in visuals.items()}

        if self.is_distributed:

            def gather(tensor: Tensor) -> Tensor:
                gathered_shape = (self.world_size, *tensor.shape)
                gathered_tensor = tensor.new_zeros(gathered_shape)
                dist.all_gather_into_tensor(gathered_tensor, tensor)
                return gathered_tensor.flatten(0, 1)

            visuals = {k: gather(v) for k, v in visuals.items()}
        if self.cfg.use_wandb and self.is_main_process:
            max_visual_len = max(v.shape[1] for v in visuals.values())
            for k, v in visuals.items():
                if v.shape[1] < max_visual_len:
                    pad_shape = (v.shape[0], max_visual_len - v.shape[1], *v.shape[2:])
                    visuals[k] = torch.cat([v, v.new_zeros(*pad_shape)], dim=1)
            combined = (
                torch.stack([visuals[key] for key in self.cfg.visual_keys], dim=2)
                .cpu()
                .numpy()
            )
            combined = eo.rearrange(
                combined,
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

    def save_checkpoint(self):
        if not self.is_main_process:
            return

        ckpt = dict(
            step=self.step + 1,
            epoch=self.epoch,
            cfg=self.cfg.model_dump(),
            model=self.raw_model.state_dict(),
        )
        ckpt_path = self.run_dir / "checkpoint.pt.new"

        # Save then replace to avoid writing partial checkpoints
        torch.save(ckpt, ckpt_path)
        final_path = ckpt_path.with_suffix("")
        ckpt_path.replace(final_path)


def load_ckpt(
    path: Path | str, device: torch.device | str = "cuda", verbose: bool = False
) -> tuple[DiTo, Config]:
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
        print(f"Loading autoencoder from {ckpt_path=}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if "latent_noise_range" not in ckpt["cfg"]:
        ckpt["cfg"]["latent_noise_range"] = (0.0, 1.0)

    cfg = Config.model_validate(ckpt["cfg"])
    model = DiTo(
        input_size_HW=cfg.input_size_HW,
        patch_size_thw=cfg.patch_size_thw,
        padding_LRTB=cfg.padding_LRTB,
        input_means=cfg.input_means,
        input_stds=cfg.input_stds,
        dims=cfg.dims,
        n_blocks=cfg.n_blocks,
        block_types=cfg.block_types,
        cond_dim=cfg.cond_dim,
        spatial_cfg=cfg.spatial_cfg,
        exnorm=cfg.exnorm,
        latent_dim=cfg.latent_dim,
        flow_type=cfg.flow_type,
    )

    ckpt["model"] = {
        k: v for k, v in ckpt["model"].items() if not k.startswith("lpips.")
    }
    model.load_state_dict(ckpt["model"])
    model.to(device)
    return model, cfg


@parse_config
def main(cfg: Config):
    torch._dynamo.config.cache_size_limit = max(
        64, torch._dynamo.config.cache_size_limit
    )

    try:
        trainer = Trainer(cfg)
        trainer.run()
    finally:
        if hasattr(trainer, "profiler") and trainer.profiler is not None:
            trainer.profiler.stop()
            trainer.profiler = None
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
