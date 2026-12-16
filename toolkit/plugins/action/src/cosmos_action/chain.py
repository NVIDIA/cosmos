# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Continue a trajectory from predicted frames, then publish a single silent MP4."""

import asyncio
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.generate import Effective
from cosmos_toolkit.outputs import save_media

from .trajectory import Trajectory
from .verification import Verification


class Chunk(Verification):
    start: int
    request_id: str
    model: str | None
    effective: Effective
    reported_actions: Trajectory | None


def starts(length, steps):
    # Align a short tail to the end. Every request contains only recorded actions.
    last = length - steps
    return [*range(0, last, steps), last]


def can_chain():
    return shutil.which("ffmpeg") is not None


async def ffmpeg(*args):
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        *args,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        if await process.wait():
            raise ToolkitError("backend_error", "Could not decode or join the predicted video", 6)
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        raise


async def read_file(path):
    with path.open("rb") as stream:
        while data := stream.read(65536):
            yield data


async def encode(folder, fps, target):
    await ffmpeg(
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        folder / "%d.png",
        "-an",
        "-c:v",
        "mpeg4",
        "-q:v",
        "2",
        "-pix_fmt",
        "yuv420p",
        target,
    )


async def decode(path, limit, sync):
    await ffmpeg(
        "-f",
        "mov",
        "-i",
        path,
        "-map",
        "0:V:0",
        *sync,
        # FFmpeg's default YUV-to-RGB conversion can darken the image at each handoff.
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int+bicubic",
        "-frames:v",
        str(limit),
        "-start_number",
        "0",
        path.parent / "part-%d.png",
    )


async def preflight(base, fps):
    # Verify both codecs and the frame sync option before paying for any predictions.
    # Older FFmpeg uses -vsync. Newer versions removed it in favor of -fps_mode.
    folder = base / "check"
    folder.mkdir()
    Image.new("RGB", (32, 32)).save(folder / "0.png")
    path = folder / "test.mp4"
    try:
        await encode(folder, fps, path)
        for sync in (("-fps_mode", "passthrough"), ("-vsync", "0")):
            try:
                await decode(path, 1, sync)
                if (folder / "part-0.png").exists():
                    return sync
            except ToolkitError:
                continue
    except (ToolkitError, OSError):
        pass
    raise ToolkitError("configuration", "Chaining requires FFmpeg with PNG and MPEG-4 support", 3)


async def keep_frames(path, start, stop, steps, size, sync):
    # Keep the preceding prediction at the join, never the next call's reconstruction
    # of that image. Decode one extra frame to detect unexpectedly long clips.
    await decode(path, steps + 2, sync)
    base = path.parent
    if len(list(base.glob("part-*.png"))) != steps + 1:
        raise ToolkitError("backend_error", f"Expected {steps + 1} predicted frames", 6)
    for j in range(steps + 1):
        frame = base / f"part-{j}.png"
        with Image.open(frame) as decoded:
            if size is not None and decoded.size != size:
                raise ToolkitError("backend_error", "Inconsistent predicted frame sizes", 6)
            size = decoded.size
        if (start and j == 0) or start + j > stop:
            frame.unlink()
        else:
            frame.rename(base / f"{start + j}.png")
    return size


def combine_reports(chunks):
    rows = []
    for chunk in chunks:
        echo = chunk.reported_actions
        start = chunk.start
        if echo is None or rows[start:] != echo[: len(rows) - start]:
            return None
        rows[start:] = echo
    return rows


async def chain_video(ctx, inputs, image, steps, fps, generate):
    if not can_chain():
        raise ToolkitError("configuration", "Install FFmpeg on PATH to chain predictions", 3)
    rows = inputs.actions
    offsets = starts(len(rows), steps)
    chunks = []
    size = None
    try:
        with TemporaryDirectory() as folder:
            base = Path(folder)
            sync = await preflight(base, fps)
            path = base / "clip.mp4"
            for start, stop in zip(offsets, [*offsets[1:], len(rows)], strict=True):
                video, echo, validation = await generate(image, rows[start : start + steps], path)
                chunks.append(
                    Chunk(
                        start=start,
                        request_id=video.request_id,
                        model=video.model,
                        effective=video.effective,
                        reported_actions=echo,
                        **validation.model_dump(),
                    )
                )
                ctx.observe("action_chunk", {"start": start, "request_id": video.request_id})
                size = await keep_frames(path, start, stop, steps, size, sync)
                image = base / f"{stop}.png"

            joined = base / "joined.mp4"
            await encode(base, fps, joined)
            saved = await save_media(
                ctx,
                read_file(joined),
                name="video.mp4",
                mime="video/mp4",
                model=chunks[0].model if all(c.model == chunks[0].model for c in chunks) else None,
                request_id=None,
                output=inputs.output,
            )
            return saved, chunks, combine_reports(chunks)
    except OSError as exc:
        raise ToolkitError("output_write", "Cannot stage the predicted video", 1) from exc
