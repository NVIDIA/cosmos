# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations. Times are seconds relative to the start of the video."""

import io
import math
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .contracts import ToolkitError


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    duration: float
    playback_fps: Fraction | None


@dataclass(frozen=True)
class Sample:
    index: int
    seconds: float
    jpeg: bytes


def _open(path: Path):
    try:
        import av
    except ImportError as exc:
        raise ToolkitError(
            "configuration", "Install cosmos-toolkit[video] for decoding", 3
        ) from exc
    try:
        reader = av.open(str(path.resolve()), options={"protocol_whitelist": "file"})
    except (OSError, ValueError) as exc:
        raise ToolkitError("invalid_input", "Could not open the local video", 2) from exc
    if not reader.streams.video:
        reader.close()
        raise ToolkitError("invalid_input", "Input has no video stream", 2)
    return reader


def probe(path: Path) -> VideoInfo:
    with _open(path) as reader:
        stream = reader.streams.video[0]
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif reader.duration is not None:
            duration = reader.duration / 1_000_000
        else:
            raise ToolkitError("invalid_input", "Video duration is unavailable", 2)
        return VideoInfo(stream.width, stream.height, duration, stream.average_rate)


def sample_frames(path: Path, fps: int) -> Iterator[Sample]:
    """Yield the first available frame in each occupied sampling interval, using source PTS."""
    if fps <= 0:
        raise ValueError("Sampling FPS must be positive")
    first_pts = None
    last_interval = -1
    with _open(path) as reader:
        for index, frame in enumerate(reader.decode(video=0)):
            if frame.pts is None:
                raise ToolkitError("invalid_input", "A frame has no presentation timestamp", 2)
            pts = frame.pts * frame.time_base
            if first_pts is None:
                first_pts = pts
            seconds = pts - first_pts
            interval = math.floor(seconds * fps)
            if interval <= last_interval:
                continue
            last_interval = interval
            encoded = io.BytesIO()
            frame.to_image().save(encoded, format="JPEG")
            yield Sample(index, float(seconds), encoded.getvalue())


def clip(path: Path, start: float, end: float) -> bytes:
    """Encode the half-open interval [start, end) as MP4 with optional source audio."""
    if not (0 <= start < end and math.isfinite(end)):
        raise ValueError("Expected a finite interval with 0 <= start < end")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-ss",
        str(start),
        "-i",
        str(path.resolve()),
        "-t",
        str(end - start),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-bf",
        "0",
        "-fps_mode",
        "passthrough",
        "-c:a",
        "aac",
        "-movflags",
        "frag_keyframe+empty_moov",
        "-f",
        "mp4",
        "pipe:1",
    ]
    try:
        return subprocess.run(args, capture_output=True, check=True).stdout
    except FileNotFoundError as exc:
        raise ToolkitError("configuration", "Install ffmpeg to clip or chunk video", 3) from exc
    except subprocess.CalledProcessError as exc:
        raise ToolkitError("invalid_input", "Could not encode the video interval", 2) from exc


def chunk(path: Path, seconds: float) -> Iterator[bytes]:
    """Yield contiguous MP4 clips. The final clip may be shorter."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Chunk duration must be finite and positive")
    duration = probe(path).duration
    for index in range(math.ceil(duration / seconds)):
        yield clip(path, index * seconds, min((index + 1) * seconds, duration))
