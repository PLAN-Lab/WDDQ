import json
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import tqdm
from torch.utils.data import Dataset

from wddq.dataset import ASSETS_PATH
from wddq.dataset.io import read_frames
from wddq.nn.functional import pad_symmetric


class FrameDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        versions: list[str],
        seq_len: int,
        resize_height: int | None = None,
        resize_width: int | None = None,
        pad_to_shape: tuple[int, int] | None = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
    ):
        assert all(
            version in ("c06", "c07", "c08", "c09", "c10") for version in versions
        )
        assert Path(data_dir).exists()
        assert 0 <= rank < world_size

        self.versions = versions
        self.seq_len = seq_len
        self.resize_height = resize_height
        self.resize_width = resize_width
        self.pad_to_shape = pad_to_shape
        self.data_dir = Path(data_dir)
        self.rank = rank
        self.world_size = world_size

        if pad_to_shape is not None:
            H, W = 360, 640  # Minecraft dataset resolution
            height, width = pad_to_shape
            if H > height or W > width:
                raise ValueError("cannot pad to smaller size")
            if H < height and W < width:
                warnings.warn("frames are being padded on both height and width?")

            pad_left = (width - W) // 2
            pad_right = width - W - pad_left
            pad_top = (height - H) // 2
            pad_bottom = height - H - pad_top
            self.padding = (pad_left, pad_right, pad_top, pad_bottom)
        else:
            self.padding = None

        self.trajectories = []
        for version in versions:
            with open(ASSETS_PATH / f"{version}_index.jsonl", "r") as f:
                for line in f:
                    self.trajectories.append(json.loads(line))
        self.index = []

        for traj_id, traj in enumerate(
            tqdm.tqdm(
                self.trajectories,
                desc="indexing",
                ncols=88,
                mininterval=3.0,
            )
        ):
            if traj["nframes"] < seq_len + 1:
                continue

            n_seq = round((traj["nframes"] - 1) / seq_len)
            start_ts = [
                round(t) for t in np.linspace(0, traj["nframes"] - seq_len - 1, n_seq)
            ]
            for start_t in start_ts:
                self.index.append((traj_id, start_t))

        random.Random(seed).shuffle(self.index)

    def __len__(self):
        return len(self.index) // self.world_size

    def __getitem__(self, index):
        traj_id, start_t = self.index[self.rank + index * self.world_size]

        frames = read_frames(
            [
                self.data_dir / dirpath / "frames.mp4"
                for dirpath in self.trajectories[traj_id]["dirpaths"]
            ],
            start=start_t,
            stop=start_t + self.seq_len + 1,
            resize_height=self.resize_height,
            resize_width=self.resize_width,
        )
        frames = torch.from_numpy(frames)

        if self.padding is not None:
            frames = pad_symmetric(frames, self.padding)

        return frames
