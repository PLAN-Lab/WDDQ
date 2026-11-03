import argparse
import json
import random
from pathlib import Path

import numpy as np
import tqdm

from wddq.dataset import ASSETS_PATH
from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("n_samples", type=int)
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    parser.add_argument("--versions", default="c08,c10")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    trajectories = []
    for version in args.versions.split(","):
        version = version.strip()
        with open(ASSETS_PATH / f"{version}_index.jsonl", "r") as f:
            for line in f:
                trajectories.append(json.loads(line))
    traj_weights = [traj["nframes"] for traj in trajectories]
    assert all(traj_len > 0 for traj_len in traj_weights)
    for i, traj in enumerate(trajectories):
        traj["id"] = i

    rng = random.Random(args.seed)
    ref_batch = []
    pbar = tqdm.tqdm(total=args.n_samples, ncols=88)
    while len(ref_batch) < args.n_samples:
        i = rng.choices(range(len(trajectories)), weights=traj_weights, k=1)[0]
        traj = trajectories[i]
        traj_weights[i] -= 1
        t = rng.randrange(traj["nframes"])

        frame = read_frames(
            [args.data_dir / dirpath / "frames.mp4" for dirpath in traj["dirpaths"]],
            start=t,
            stop=t + 1,
        )[0]
        ref_batch.append(frame)
        pbar.update(1)

    ref_batch = np.stack(ref_batch)
    np.save(ASSETS_PATH / f"ref_batch_{args.n_samples}.npy", ref_batch)


if __name__ == "__main__":
    main()
