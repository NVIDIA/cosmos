# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Resolve user media to references understood by remote model endpoints."""

import base64
import mimetypes
from pathlib import Path
from typing import Literal
from urllib.parse import unquote_to_bytes, urlsplit

from .contracts import ToolkitError

MAX_INLINE_BYTES = 64 * 1024 * 1024


def scheme(source: str) -> str:
    """Return an empty scheme for local paths and keep inline data out of the URL parser."""
    if source[:5].lower() == "data:":
        return "data"
    try:
        ref = urlsplit(source)
        if ref.scheme in {"http", "https"}:
            if not ref.hostname or not source.isprintable():
                raise ValueError("Invalid HTTP(S) URL")
            _ = ref.port  # Reading the port also validates its syntax and range.
        return ref.scheme
    except ValueError as exc:
        raise ToolkitError("invalid_input", "Invalid media reference", 2) from exc


def local_file(source: str, kind: str) -> tuple[Path, str]:
    """Return the existing local file and the MIME type for its requested media kind."""
    try:
        path = Path(source).expanduser()
        mime = mimetypes.guess_type(path.name)[0]
        if mime and mime.startswith(f"{kind}/") and path.is_file():
            return path, mime
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolkitError("invalid_input", f"Could not read the local {kind}", 2) from exc
    raise ToolkitError("invalid_input", f"Expected a local {kind} file", 2)


def data_url(mime: str, content: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"


class InlineBudget:
    def __init__(self):
        self.remaining = MAX_INLINE_BYTES

    def consume(self, size: int) -> None:
        if size > self.remaining:
            raise ToolkitError("invalid_input", "Inline media exceeds 64 MiB per request", 2)
        self.remaining -= size

    def count_data_url(self, url: str) -> None:
        header, _, payload = url.partition(",")
        data = unquote_to_bytes(payload)
        if header.lower().endswith(";base64"):
            self.consume(len(b"".join(data.split()).rstrip(b"=")) * 3 // 4)
        else:
            self.consume(len(data))


def resolve(
    source: str, kind: Literal["image", "video"], budget: InlineBudget | None = None
) -> str:
    """Keep web references intact and read local files in place."""
    protocol = scheme(source)
    if protocol in {"http", "https"}:
        return source
    if protocol:
        raise ToolkitError("invalid_input", "Expected a local path or HTTP(S) URL", 2)
    path, mime = local_file(source, kind)
    budget = budget or InlineBudget()
    try:
        with path.open("rb") as stream:
            content = stream.read(budget.remaining + 1)
        budget.consume(len(content))
        return data_url(mime, content)
    except OSError as exc:
        raise ToolkitError("invalid_input", f"Could not read the local {kind}", 2) from exc
