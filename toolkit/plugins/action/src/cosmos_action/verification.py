# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check downloaded media independently of the provider's optional report."""

import math
import shutil
from pathlib import Path

from pydantic import Field

from cosmos_toolkit import Empty, ToolkitError, discovery


class Observed(Empty):
    frames: int
    fps: float | None
    resolution: str


class Verification(Empty):
    observed: Observed | None = None
    warnings: list[str] = Field(default_factory=list)


def video_probe(ctx):
    # Only opt into the optional video distribution. Honor disabled plugins and
    # avoid importing unrelated tools that happen to register the same command.
    owners = discovery.discover().owners("video")
    if len(owners) != 1 or not owners[0].manifest:
        return None
    if owners[0].manifest.distribution != "cosmos-video" or not shutil.which("ffprobe"):
        return None
    try:
        return discovery.resolve(ctx.runtime, "video").commands().get("probe")
    except ToolkitError:
        return None


async def measure(ctx, probe, path: Path) -> Observed:
    from cosmos_video.sampling import capture, local_command, version_async

    await version_async("ffprobe")
    info = await probe.run(ctx, probe.Input(video=path), Empty())
    # The video plugin reports stream metadata. Decode and count frames rather
    # than multiplying duration by the average frame rate.
    raw = await capture(
        *local_command(
            "ffprobe",
            "-select_streams",
            "V:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        )
    )
    return Observed(frames=int(raw), fps=info.fps, resolution=f"{info.width}x{info.height}")


async def verify(ctx, probe, video, expected: Observed) -> Verification:
    if probe is None:
        return Verification()
    try:
        actual = await measure(ctx, probe, Path(video.path))
    except Exception:
        # A failed optional check must not discard a completed and potentially
        # billable result, leak a third-party error, or cause another submission.
        return Verification(warnings=["Video inspection failed. Check the saved MP4 with ffprobe."])

    warnings = []
    for field, observed in actual.model_dump().items():
        if observed is None:
            warnings.append(f"Could not measure {field}")
            continue
        for label, source in (("requested", expected), ("reported", video.effective)):
            value = getattr(source, field)
            if value is None:
                continue
            if field == "fps" and math.isclose(observed, value, rel_tol=1e-5):
                continue
            if value != observed:
                warnings.append(f"Measured {field} {observed} differs from {label} {value}")
    return Verification(observed=actual, warnings=warnings)
