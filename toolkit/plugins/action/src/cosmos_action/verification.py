# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check downloaded media independently of the provider's optional report."""

import math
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


def frame_io(ctx):
    # Only opt into the optional video distribution. Honor disabled plugins and
    # avoid importing unrelated tools that happen to register the same command.
    owners = discovery.discover().owners("video")
    if len(owners) != 1 or not owners[0].manifest:
        return None
    if owners[0].manifest.distribution != "cosmos-video":
        return None
    try:
        video = discovery.resolve(ctx.runtime, "video")
        io = getattr(video, "frame_io", None)
        return io if getattr(io, "API_VERSION", None) == 1 else None
    except ToolkitError:
        return None


async def video_capabilities(io, fps):
    result = {}
    for name, check, args in (
        ("chain", "check_chain", (fps,)),
        ("video_validation", "check_inspection", ()),
    ):
        result[name] = False
        if io is None:
            result[name + "_reason"] = "Install and enable cosmos-video with frame I/O v1"
            continue
        try:
            await getattr(io, check)(*args)
        except ToolkitError as exc:
            result[name + "_reason"] = str(exc)
        else:
            result[name] = True
    return result


async def verify(io, video, expected: Observed) -> Verification:
    if io is None:
        return Verification()
    try:
        info = await io.inspect(Path(video.path))
        actual = Observed(
            frames=info.frames, fps=info.fps, resolution=f"{info.width}x{info.height}"
        )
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
