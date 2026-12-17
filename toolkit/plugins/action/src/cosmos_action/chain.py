# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Continue a trajectory from predicted frames, then publish a single silent MP4."""

from pathlib import Path
from tempfile import TemporaryDirectory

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


async def read_file(path):
    with path.open("rb") as stream:
        while data := stream.read(65536):
            yield data


def combine_reports(chunks):
    rows = []
    for chunk in chunks:
        echo = chunk.reported_actions
        start = chunk.start
        if echo is None or rows[start:] != echo[: len(rows) - start]:
            return None
        rows[start:] = echo
    return rows


async def chain_video(ctx, inputs, image, steps, fps, generate, io):
    if io is None:
        raise ToolkitError(
            "configuration", "Enable the video plugin with frame I/O v1 to assemble predictions", 3
        )
    rows = inputs.actions
    offsets = starts(len(rows), steps)
    chunks = []
    try:
        with TemporaryDirectory() as folder:
            base = Path(folder)
            sequence = await io.prepare(base / "frames", fps)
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
                # Keep the previous prediction at a join, skipping the reconstructed input.
                image = await sequence.append(
                    path,
                    expected=steps + 1,
                    start=1 if start or inputs.generated_only else 0,
                    stop=stop - start + 1,
                )

            joined = base / "joined.mp4"
            await sequence.encode(joined)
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
