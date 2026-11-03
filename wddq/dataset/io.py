import warnings
from pathlib import Path
from typing import Literal, Sequence

import av
import numpy as np


def read_frames(
    filepaths: Sequence[Path | str] | Path | str,
    start: int = 0,
    stop: int | None = None,
    resize_height: int | None = None,
    resize_width: int | None = None,
    resize_interpolation: Literal[
        "POINT", "BILINEAR", "FAST_BILINEAR", "BICUBIC", "AREA", "LANCZOS"
    ] = "FAST_BILINEAR",
) -> np.ndarray:
    """Reads a slice of frames from one or more mp4 files.

    Assumes videos are saved with constant frame rate and known frame counts. When
    multiple videos are provided, the slice is taken as if the videos were concatenated.

    Returns (N, H, W, C) uint8 array.
    """

    if isinstance(filepaths, (str, Path)):
        filepaths = [filepaths]
    if start < 0:
        raise ValueError("start must be >= 0")
    if stop is None and len(filepaths) > 1:
        raise ValueError("stop must be provided when reading from multiple videos")
    if stop is not None and stop <= start:
        raise ValueError("stop must be > start")
    if (resize_height is None) != (resize_width is None):
        raise ValueError("Either provide both resize_height and resize_width, or provide neither")

    frames: np.ndarray | None = None
    video_start = 0
    global_t = 0

    for filepath in filepaths:
        if Path(filepath).is_dir():
            raise ValueError(f"Expected file path, got directory: {filepath}")
        if not Path(filepath).exists():
            raise FileNotFoundError(f"File {filepath} does not exist")

        with av.open(str(filepath), mode="r") as container:
            if not container.streams.video:
                raise ValueError(f"Video at {filepath} appears empty or unreadable")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"

            video_length = int(stream.frames)
            if video_length <= 0:
                raise NotImplementedError(
                    f"Video at {filepath} has an unknown frame count, currently unsupported"
                )

            overlap_start = max(start, video_start)
            overlap_stop = (
                min(stop, video_start + video_length)
                if stop is not None
                else (video_start + video_length)
            )
            if overlap_start < overlap_stop:
                local_start = overlap_start - video_start
                local_stop = overlap_stop - video_start
                frame_shape = (
                    (resize_height, resize_width, 3)
                    if resize_height is not None and resize_width is not None
                    else (
                        stream.codec_context.height,
                        stream.codec_context.width,
                        3,
                    )
                )
                if frames is None:
                    if stop is None:
                        frames = np.empty((video_length - start, *frame_shape), dtype=np.uint8)
                    else:
                        frames = np.empty((stop - start, *frame_shape), dtype=np.uint8)

                pts_origin = stream.start_time or 0
                avg_rate = stream.average_rate
                time_base = stream.time_base
                can_seek_by_frame = (
                    local_start > 0 and avg_rate is not None and time_base is not None
                )
                if local_start > 0 and not can_seek_by_frame:
                    warnings.warn(f"Unable to seek video at {filepath}")

                # mp4 seeks can land on a keyframe displayed a few frames after the target
                # (with B-frame reordering, keyframe presentation timestamps lead their decode
                # timestamps by a variable amount). Seek a margin early, and if the first
                # decoded frame is still past local_start, retry with a larger margin.
                margin = 1
                while True:
                    seek_frame = max(local_start - margin, 0)
                    if can_seek_by_frame:
                        assert avg_rate is not None and time_base is not None
                        seek_ts = pts_origin + int(seek_frame / float(avg_rate) / float(time_base))
                        container.seek(max(seek_ts, 0), stream=stream, backward=True)

                    overshot = False
                    first = True
                    for t, frame in enumerate(container.decode(stream)):
                        if can_seek_by_frame:
                            if frame.pts is None or frame.time_base is None:
                                continue
                            assert avg_rate is not None
                            t_sec = float((frame.pts - pts_origin) * frame.time_base)
                            t = round(t_sec * float(avg_rate))
                            if first and t > local_start and seek_frame > 0:
                                overshot = True
                                break
                            first = False

                        if t < local_start:
                            continue
                        if t >= local_stop:
                            break

                        if resize_height is not None and resize_width is not None:
                            frame = frame.reformat(
                                width=resize_width,
                                height=resize_height,
                                format="rgb24",
                                interpolation=resize_interpolation,
                            )
                            img = frame.to_ndarray()
                        else:
                            img = frame.to_ndarray(format="rgb24")

                        frames[global_t] = img
                        global_t += 1

                    if not overshot:
                        break
                    margin *= 8

        video_start += video_length
        if stop is not None and video_start >= stop:
            break

    if stop is not None and stop > video_start:
        raise ValueError(f"Requested stop {stop} exceeds total video length {video_start}")
    if stop is not None and global_t != stop - start:
        raise ValueError(f"Expected {stop - start} frames, but got {global_t} frames")
    if frames is None:
        raise ValueError("No frames were decoded for the requested slice")
    return frames
