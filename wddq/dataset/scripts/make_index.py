import argparse
import gzip
import json
from pathlib import Path

import tqdm

from wddq.dataset import ASSETS_PATH


def main(data_dir: Path, version: str):
    """Create {version}_index.jsonl file where each line is of the format:
    {"nframes": 1234, "dirpaths": [...]}
    """
    assert version in ("c06", "c07", "c08", "c09", "c10")

    prev_session_id = prev_episode_id = prev_server_tick = None
    index = []
    trajectory_dirpaths = []
    trajectory_length = 0

    with open(ASSETS_PATH / f"{version}_index.inprogress.jsonl", "w"):
        pass

    dirpaths = sorted(data_dir.glob(f"{version}/?????/"))
    for i, dirpath in enumerate(tqdm.tqdm(dirpaths, ncols=88)):
        if not (dirpath / "info.json").exists():
            continue

        with open(dirpath / "info.json", "r") as f:
            info = json.load(f)

        session_id = info["session_id"]
        episode_id = int(dirpath.name)
        with gzip.open(dirpath / "raw_metadata.jsonl.gz", "rt") as f:
            server_tick = json.loads(f.readline())["serverTick"]

        if prev_session_id is not None and not (
            session_id == prev_session_id
            and episode_id == prev_episode_id + 1  # type: ignore
            and abs(server_tick - prev_server_tick - 6000) < 5
        ):
            index.append(
                {
                    "nframes": trajectory_length,
                    "dirpaths": trajectory_dirpaths,
                }
            )
            trajectory_dirpaths = []
            trajectory_length = 0

        trajectory_dirpaths.append(str(Path(dirpath.parent.name) / dirpath.name))
        trajectory_length += info["length"]

        prev_session_id = session_id
        prev_episode_id = episode_id
        prev_server_tick = server_tick
        if (i + 1) % 500 == 0:
            with open(ASSETS_PATH / f"{version}_index.inprogress.jsonl", "a") as f:
                for trajectory_data in index:
                    f.write(json.dumps(trajectory_data) + "\n")
            index.clear()

    if len(trajectory_dirpaths) > 0:
        index.append(
            {
                "nframes": trajectory_length,
                "dirpaths": trajectory_dirpaths,
            }
        )

    with open(ASSETS_PATH / f"{version}_index.inprogress.jsonl", "a") as f:
        for trajectory_data in index:
            f.write(json.dumps(trajectory_data) + "\n")
    Path(ASSETS_PATH / f"{version}_index.inprogress.jsonl").replace(
        ASSETS_PATH / f"{version}_index.jsonl"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("version", choices=["c06", "c07", "c08", "c09", "c10"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(data_dir=args.data_dir, version=args.version)
