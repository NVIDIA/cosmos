# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Publish completed media into the caller's workspace or the current job directory."""

import mimetypes
from collections.abc import AsyncIterable
from pathlib import Path
from uuid import uuid4

import httpx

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


async def _mp4_upload(chunks, declared):
    first = await anext(chunks, b"")
    has_file_type = len(first) >= 16 and first[4:8] == b"ftyp"
    if not first or first.lstrip().startswith(b"<") or (not declared and not has_file_type):
        raise ToolkitError("invalid_input", "Expected an MP4 file from the video URL", 2)
    yield first
    async for chunk in chunks:
        yield chunk


def source_url(source: str) -> httpx.URL:
    try:
        url = httpx.URL(source)
    except httpx.InvalidURL as exc:
        raise ToolkitError("invalid_input", "Invalid media reference", 2) from exc
    if url.scheme and (url.scheme not in {"http", "https"} or not url.host):
        raise ToolkitError("invalid_input", "Expected a local file or HTTP(S) URL", 2)
    return url


async def source_file(ctx: Context, source: str, kind: str) -> Path:
    """Open local media in place and place downloaded inputs in the current job directory."""
    url = source_url(source)
    if not url.scheme:
        path = Path(source).expanduser()
        mime = mimetypes.guess_type(path.name)[0] or ""
        if path.is_file() and mime.startswith(kind + "/"):
            return path
        raise ToolkitError("invalid_input", f"Expected a local {kind} file", 2)
    # Model endpoint credentials must never be sent to the media host.
    async with httpx.AsyncClient(follow_redirects=True) as client:
        async with client.stream("GET", url) as response:
            mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            chunks = response.aiter_bytes(chunk_size=65536)
            if kind == "video" and mime in {"", "application/octet-stream", "video/mp4"}:
                mime, chunks = "video/mp4", _mp4_upload(chunks, declared=mime == "video/mp4")
            if response.status_code != 200 or not mime.startswith(kind + "/"):
                raise ToolkitError("invalid_input", f"Could not retrieve the requested {kind}", 2)
            name = f"input-{uuid4().hex}{mimetypes.guess_extension(mime) or ''}"
            saved = await save_media(ctx, chunks, name=name, mime=mime, model=None, request_id=None)
            return Path(saved.path)
