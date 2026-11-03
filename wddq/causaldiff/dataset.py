import itertools
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from wddq.dataset import ASSETS_PATH
from wddq.dataset.action_tokenizer import ActionTokenizer

logger = logging.getLogger(__name__)


class LatentDataset(Dataset):
    """Pre-encoded latents (from autoencoder/scripts/preencode.py) paired with actions read
    from the trajectory's actions.jsonl files and tokenized on the fly."""

    def __init__(
        self,
        latent_dirs: list[str | Path],
        data_dir: str | Path,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
    ):
        assert 0 <= rank < world_size

        self.latent_dirs = [Path(d) for d in latent_dirs]
        self.data_dir = Path(data_dir)
        self.rank = rank
        self.world_size = world_size
        self.tokenizer = ActionTokenizer()

        # Episode dirpaths of each trajectory, per version (latents are named by trajectory index).
        self.dirpaths: dict[str, list[list[str]]] = {}
        self.index = []
        self.seq_len = None
        for latent_dir in self.latent_dirs:
            version = latent_dir.name
            assert version in ("c06", "c07", "c08", "c09", "c10")
            with open(ASSETS_PATH / f"{version}_index.jsonl", "r") as f:
                self.dirpaths[version] = [json.loads(line)["dirpaths"] for line in f]
            for filepath in sorted(latent_dir.glob("?????/?????_?????.npy")):
                start_t, stop_t = map(int, filepath.stem.split("_"))
                traj_id = int(filepath.parent.name)
                seq_len = stop_t - start_t - 1
                if self.seq_len is None:
                    self.seq_len = seq_len
                elif self.seq_len != seq_len:
                    raise ValueError(f"Sequence has length {seq_len}, expected {self.seq_len}")
                self.index.append((version, filepath, traj_id, start_t))

        random.Random(seed).shuffle(self.index)

    def __len__(self):
        return len(self.index) // self.world_size

    def read_actions(self, version: str, traj_id: int, start_t: int) -> list[dict]:
        """Actions start_t, ..., start_t + seq_len - 1 of the trajectory, whose episodes'
        actions.jsonl files are concatenated as in read_frames."""
        assert self.seq_len is not None

        def lines():
            for dirpath in self.dirpaths[version][traj_id]:
                with open(self.data_dir / dirpath / "actions.jsonl", "r") as f:
                    yield from f

        actions = [
            json.loads(line) for line in itertools.islice(lines(), start_t, start_t + self.seq_len)
        ]
        if len(actions) != self.seq_len:
            raise ValueError(
                f"{version} trajectory {traj_id}: expected {self.seq_len} actions from {start_t=}"
            )
        return actions

    def __getitem__(self, index):
        version, filepath, traj_id, start_t = self.index[self.rank + index * self.world_size]

        obs = np.load(filepath)
        obs = torch.tensor(obs, dtype=torch.float16)

        keybd, click, mouse = zip(
            *(self.tokenizer.encode(a) for a in self.read_actions(version, traj_id, start_t))
        )
        keybd = torch.from_numpy(np.stack(keybd)).to(torch.bool)
        click = torch.from_numpy(np.stack(click)).to(torch.bool)
        mouse = torch.from_numpy(np.stack(mouse)).to(torch.float32)

        return obs, keybd, click, mouse
