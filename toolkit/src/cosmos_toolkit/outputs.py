# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Publish completed media into the caller's workspace or the current job directory."""

import mimetypes
import socket
import ssl
from collections.abc import AsyncIterable
from pathlib import Path
from urllib.request import getproxies, proxy_bypass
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


def too_large(kind: str, limit: int) -> ToolkitError:
    return ToolkitError("invalid_input", f"Input {kind} exceeds {limit:,} bytes", 2)


async def _bounded(chunks, limit, kind):
    received = 0
    async for chunk in chunks:
        received += len(chunk)
        if received > limit:
            raise too_large(kind, limit)
        yield chunk


# The OS and TLS errors under a failed download, and the short cause each names.
_CONNECTION_CAUSES = (
    (socket.gaierror, "could not resolve the host"),
    (ConnectionRefusedError, "connection refused"),
    (ssl.SSLError, "TLS error"),
)


def _connection_cause(exc: BaseException) -> str | None:
    """Find the OS or TLS error that httpx, httpcore and anyio wrap a download failure around."""
    pending, seen = [exc], set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        for kind, cause in _CONNECTION_CAUSES:
            if isinstance(error, kind):
                return cause
        # anyio raises one OSError from a group of the errors of every address it tried.
        if isinstance(error, BaseExceptionGroup):
            pending.extend(error.exceptions)
        # httpcore's pool re-raises `from None`, which keeps the cause only as the context.
        pending.extend(link for link in (error.__cause__, error.__context__) if link is not None)
    return None


def _proxied(url: httpx.URL) -> bool:
    """Whether the environment, which httpx reads too, sends this URL through a proxy."""
    proxies = getproxies()
    return bool(proxies.get(url.scheme) or proxies.get("all")) and not proxy_bypass(url.host)


def _download_error(exc: httpx.RequestError, kind: str) -> ToolkitError:
    """Blame the media URL, not the model endpoint, for a failed input download."""
    try:
        url = exc.request.url
    except RuntimeError:
        host, route = "its host", ""
    else:
        # The connection that failed may be the one to the proxy, so say that there is one.
        host, route = url.host, " through the configured proxy" if _proxied(url) else ""
    if isinstance(exc, httpx.TooManyRedirects):
        return ToolkitError("invalid_input", f"The {kind} URL redirects too many times", 2)
    if isinstance(exc, httpx.UnsupportedProtocol):
        return ToolkitError("invalid_input", f"The {kind} URL redirects off HTTP(S)", 2)
    # httpx re-raises a malformed Location `from None`, which keeps the cause only as the context.
    if isinstance(exc.__context__, httpx.InvalidURL):
        return ToolkitError("invalid_input", f"The {kind} URL redirects to an invalid URL", 2)
    if isinstance(exc, httpx.DecodingError):
        return ToolkitError("invalid_input", f"The {kind} from {host} could not be decoded", 2)
    if isinstance(exc, httpx.TimeoutException):
        failure = "timed out"
    else:
        cause = _connection_cause(exc)
        failure = f"failed ({cause})" if cause else "failed"
    return ToolkitError(
        "media_unreachable", f"Downloading the {kind} from {host}{route} {failure}", 4
    )


async def source_file(ctx: Context, source: str, kind: str, limit: int | None = None) -> Path:
    """Open local media in place and place downloaded inputs in the current job directory.

    A download stops once it passes `limit` bytes, when one is given.
    """
    protocol = ctx.media.scheme(source)
    if not protocol:
        path, _ = ctx.media.local_file(source, kind)
        return path
    if protocol not in {"http", "https"}:
        raise ToolkitError("invalid_input", "Expected a local file or HTTP(S) URL", 2)

    async def check_port(request):
        # httpx accepts any number; the socket then fails with an OverflowError, not an httpx error.
        if (request.url.port or 0) > 65535:
            raise ToolkitError(
                "invalid_input", f"The {kind} URL or its redirect has an invalid port", 2
            )

    # Model endpoint credentials must never be sent to the media host.
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, event_hooks={"request": [check_port]}
        ) as client:
            async with client.stream("GET", source) as response:
                mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                chunks = response.aiter_bytes(chunk_size=65536)
                if kind == "video" and mime in {"", "application/octet-stream", "video/mp4"}:
                    mime, chunks = "video/mp4", _mp4_upload(chunks, declared=mime == "video/mp4")
                if response.status_code != 200:
                    raise ToolkitError(
                        "invalid_input",
                        f"Could not retrieve the requested {kind} (HTTP {response.status_code})",
                        2,
                    )
                if not mime.startswith(kind + "/"):
                    raise ToolkitError(
                        "invalid_input",
                        f"Could not retrieve the requested {kind} (got {mime or 'no type'})",
                        2,
                    )
                if limit is not None:
                    length = response.headers.get("content-length", "")
                    if length.isdigit() and int(length) > limit:
                        raise too_large(kind, limit)
                    chunks = _bounded(chunks, limit, kind)
                name = f"input-{uuid4().hex}{mimetypes.guess_extension(mime) or ''}"
                saved = await save_media(
                    ctx, chunks, name=name, mime=mime, model=None, request_id=None
                )
                return Path(saved.path)
    except httpx.InvalidURL as exc:
        raise ToolkitError("invalid_input", "Invalid media reference", 2) from exc
    except httpx.RequestError as exc:
        raise _download_error(exc, kind) from exc
