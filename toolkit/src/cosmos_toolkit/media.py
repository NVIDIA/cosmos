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


def data_url(mime: str, content: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"


def scheme(source: str) -> str:
    if source[:5].lower() == "data:":
        return "data"
    try:
        ref = urlsplit(source)
        host = ref.hostname
    except ValueError as exc:
        raise ToolkitError("invalid_input", "Invalid media reference", 2) from exc
    if ref.scheme in {"http", "https"} and not host:
        raise ToolkitError("invalid_input", "Invalid media reference", 2)
    return ref.scheme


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
    path = Path(source).expanduser()
    mime, _ = mimetypes.guess_type(path.name)
    if not mime or not mime.startswith(f"{kind}/"):
        raise ToolkitError("invalid_input", f"Expected a local {kind} file", 2)
    budget = budget or InlineBudget()
    try:
        if not path.is_file():
            raise OSError
        with path.open("rb") as stream:
            content = stream.read(budget.remaining + 1)
        budget.consume(len(content))
        return data_url(mime, content)
    except OSError as exc:
        raise ToolkitError("invalid_input", f"Could not read the local {kind}", 2) from exc
