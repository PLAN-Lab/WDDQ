import argparse
import logging
import time

import tqdm

from wddq.dataset import ASSETS_PATH
from wddq.dataset.contractor_utils import ContractorDownloader
from wddq.paths import DATA_DIR

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("version")
parser.add_argument("start", type=int)
parser.add_argument("stop", type=int)
parser.add_argument("--save_path", default=DATA_DIR)
parser.add_argument("--overwrite", action="store_true")
parser.add_argument("--null_act_threshold", type=int, default=3)
args = parser.parse_args()

assert args.version in ("c06", "c07", "c08", "c09", "c10")
assert args.start < args.stop

with open(ASSETS_PATH / "verified_split.txt", "r") as f:
    relative_paths = [line.strip() for line in f if line.startswith(args.version)]
print(f"version={args.version}: {len(relative_paths)=}")

downloader = ContractorDownloader(
    args.save_path,
    version=args.version,
    null_action_exclude_threshold=args.null_act_threshold,
)

for path in tqdm.tqdm(relative_paths[args.start : args.stop]):
    idx = int(path.split("/")[-1])

    episode = downloader.episode(idx)
    if (not args.overwrite) and episode.is_complete():
        log.info(f"episode at {episode.dirpath} is already done, skipping...")
        continue

    episode = downloader.download(idx)
    if not episode.download_successful():  # seems something went wrong
        log.info(f"removing episode at {episode.dirpath}...")
        episode.remove_all()
        time.sleep(1.0)
        continue

    # Write actions, events, and metadata
    episode.postprocess()
    episode.rewrite_frames()
    episode.cleanup()
