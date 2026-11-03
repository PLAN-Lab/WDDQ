import argparse
import json
from pathlib import Path

import numpy as np
import torch
import tqdm

from wddq.autoencoder.train import load_ckpt
from wddq.dataset import ASSETS_PATH
from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt", help="autoencoder run directory or checkpoint path")
    parser.add_argument("--versions", default="c08,c10")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--in_dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out_dir", type=Path, default=DATA_DIR / "latents")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    versions = [version.strip() for version in args.versions.split(",")]
    for version in versions:
        if version not in ("c06", "c07", "c08", "c09", "c10"):
            raise ValueError(f"Invalid version {version}; must be one of c06, c07, c08, c09, c10")
        if not Path(ASSETS_PATH / f"{version}_index.jsonl").exists():
            raise ValueError(f"Index file for version {version} not found")

    model, _ = load_ckpt(args.ckpt, device="cuda", verbose=True)
    model.precompute_caches(torch.device("cuda"), torch.bfloat16)
    model.eval()
    compiled_encode = torch.compile(model.encode, dynamic=False, fullgraph=True)

    obs_len = args.seq_len + 1

    for version in args.versions.split(","):
        with open(ASSETS_PATH / f"{version}_index.jsonl", "r") as f:
            index = [json.loads(line) for line in f]

        (args.out_dir / f"{version}").mkdir(exist_ok=True, parents=True)
        stop = args.stop if args.stop is not None else len(index)
        for trajectory_id in tqdm.trange(args.start, stop, desc=f"preencoding {version}", ncols=88):
            n_seq = index[trajectory_id]["nframes"] // obs_len
            for i in range(n_seq):
                t_start = i * obs_len
                t_stop = (i + 1) * obs_len

                savepath = (
                    args.out_dir / f"{version}/{trajectory_id:05}/{t_start:05}_{t_stop:05}.npy"
                )
                if i == 0:
                    savepath.parent.mkdir(exist_ok=True, parents=True)
                if savepath.exists() and not args.overwrite:
                    print(f"{savepath=} already exists, skipping...")
                    continue

                frames_THWC = read_frames(
                    [
                        args.in_dir / dirpath / "frames.mp4"
                        for dirpath in index[trajectory_id]["dirpaths"]
                    ],
                    start=t_start,
                    stop=t_stop,
                )
                frames_THWC = torch.from_numpy(frames_THWC)
                frames_1THWC = frames_THWC.unsqueeze(0).to("cuda", non_blocking=True).contiguous()
                latents_BthwD = compiled_encode(frames_1THWC, shift=True)
                latents_thwD = latents_BthwD.to(torch.float16)[0].cpu().numpy()
                np.save(savepath, latents_thwD)


if __name__ == "__main__":
    main()
