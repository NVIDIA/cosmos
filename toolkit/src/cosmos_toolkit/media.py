# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Resolve user media to references understood by remote model endpoints."""

import base64
import mimetypes
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from .contracts import ToolkitError

MAX_INLINE_BYTES = 64 * 1024 * 1024


def data_url(mime: str, content: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"


def resolve(source: str, kind: Literal["image", "video"]) -> str:
    """Keep web references intact and read local files in place."""
    try:
        ref = urlsplit(source)
        host = ref.hostname
    except ValueError as exc:
        raise ToolkitError("invalid_input", "Invalid media reference", 2) from exc
    if ref.scheme in {"http", "https"} and host:
        return source
    if ref.scheme:
        raise ToolkitError("invalid_input", "Expected a local path or HTTP(S) URL", 2)
    path = Path(source).expanduser()
    mime, _ = mimetypes.guess_type(path.name)
    if not mime or not mime.startswith(f"{kind}/"):
        raise ToolkitError("invalid_input", f"Expected a local {kind} file", 2)
    try:
        if not path.is_file():
            raise OSError
        with path.open("rb") as stream:
            content = stream.read(MAX_INLINE_BYTES + 1)
        if len(content) > MAX_INLINE_BYTES:
            raise ToolkitError(
                "invalid_input", "Local media exceeds 64 MiB. Supply an HTTP(S) URL.", 2
            )
        return data_url(mime, content)
    except OSError as exc:
        raise ToolkitError("invalid_input", f"Could not read the local {kind}", 2) from exc
