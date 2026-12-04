# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Publish completed media into the caller's workspace or the current job directory."""

from collections.abc import AsyncIterable
from pathlib import Path

from .contracts import Context, Empty, ToolkitError
from .runtime import atomic_writer


class MediaOutput(Empty):
    path: str
    mime: str
    bytes: int
    model: str | None
    request_id: str | None


async def save_media(
    ctx: Context,
    chunks: AsyncIterable[bytes],
    *,
    name: str,
    mime: str,
    model: str | None,
    request_id: str | None,
    output: Path | None = None,
) -> MediaOutput:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ToolkitError("invalid_input", "Expected a media filename", 2)
    try:
        if output is None:
            if not ctx.job_id:
                raise ToolkitError("configuration", "Default media output requires a job ID", 3)
            root = ctx.runtime.config().media.dir or ctx.runtime.home / "media"
            root = root.expanduser()
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            output = root / ctx.job_id / name
        path = output.expanduser().absolute()
        with atomic_writer(path) as stream:
            async for chunk in chunks:
                stream.write(chunk)
            size = stream.tell()
            if not size:
                raise ToolkitError("backend_error", "Backend returned empty media", 6)
    except OSError as exc:
        raise ToolkitError("output_write", "Could not write the generated media", 1) from exc
    return MediaOutput(path=str(path), mime=mime, bytes=size, model=model, request_id=request_id)
