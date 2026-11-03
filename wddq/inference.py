"""Generate a rollout from one start frame and a sequence of actions.

    python -m wddq.inference --frames episode/frames.mp4 --actions episode/actions.jsonl \
        --start 0 --n_frames 120 --out rollout.mp4

--frames is an mp4 (frame --start is used) or an image; frames must be 640x360.
--actions is a jsonl file with one action dict per frame, in the format of the dataset's
actions.jsonl (read from line --start). The output has one generated frame per action.
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from wddq.dataset.action_tokenizer import ActionTokenizer
from wddq.dataset.io import read_frames
from wddq.pretrained import HF_REPO, load_world_model

FPS = 20


def read_start_frame(path: Path, start: int) -> np.ndarray:
    if path.suffix.lower() == ".mp4":
        frame_HWC = read_frames(path, start=start, stop=start + 1)[0]
    else:
        frame_HWC = np.asarray(Image.open(path).convert("RGB"))
    if frame_HWC.shape != (360, 640, 3):
        raise ValueError(f"Expected a 640x360 frame, got {frame_HWC.shape[1]}x{frame_HWC.shape[0]}")
    return frame_HWC


def read_actions(path: Path, start: int, n_frames: int):
    with open(path) as f:
        actions = [json.loads(line) for line in f][start : start + n_frames]
    if len(actions) < n_frames:
        raise ValueError(f"{path} has only {len(actions)} actions from line {start}")
    tokenizer = ActionTokenizer()
    keybd, click, mouse = zip(*(tokenizer.encode(a) for a in actions))
    return (
        torch.from_numpy(np.stack(keybd)).unsqueeze(0),
        torch.from_numpy(np.stack(click)).unsqueeze(0),
        torch.from_numpy(np.stack(mouse)).unsqueeze(0),
    )


def write_video(frames_THWC: np.ndarray, path: Path):
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = frames_THWC.shape[2], frames_THWC.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for frame in frames_THWC:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--n_frames", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("rollout.mp4"))
    parser.add_argument("--weights", default=HF_REPO, help="Hub repo id or local directory")
    parser.add_argument("--solver_steps", type=int, default=10)
    parser.add_argument("--context_noise", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    model = load_world_model(args.weights, device=device)
    model.precompute_caches(device=device, dtype=torch.bfloat16)

    frame_11HWC = torch.from_numpy(read_start_frame(args.frames, args.start))[None, None]
    keybd_BTD, click_BT2, mouse_BT2 = read_actions(args.actions, args.start, args.n_frames)

    # shift=True pads the frame to a full 4-frame chunk, as when pre-encoding training data
    start_obs_BHWC = model.autoencoder.encode(frame_11HWC.to(device), shift=True)[:, 0]
    rollout_BTHWC = model.rollout(
        start_obs_BHWC=start_obs_BHWC,
        keybd_BTD=keybd_BTD.to(device),
        click_BT2=click_BT2.to(device),
        mouse_BT2=mouse_BT2.to(device),
        solver_steps=args.solver_steps,
        context_noise=args.context_noise,
    )
    write_video(rollout_BTHWC[0].cpu().numpy(), args.out)
    print(f"Wrote {args.n_frames} frames to {args.out}")


if __name__ == "__main__":
    main()
