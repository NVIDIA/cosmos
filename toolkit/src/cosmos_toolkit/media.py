# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Identify media sources without fetching or encoding their contents."""

import mimetypes
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import ToolkitError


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
