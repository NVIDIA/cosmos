# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations. Times are seconds relative to the start of the video."""

import io
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .contracts import ToolkitError


@dataclass(frozen=True)
class Sample:
    index: int
    seconds: float
    jpeg: bytes


def _open(path: Path):
    try:
        import av
        import PIL.Image  # noqa: F401  # PyAV uses Pillow to encode sampled frames.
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
