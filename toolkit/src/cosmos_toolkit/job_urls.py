# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep signed HTTP URLs out of public job documents, including nested media blocks."""

import re
from collections.abc import Callable
from typing import Any
from uuid import uuid4

_URL = re.compile(r'https?://[^\s<>"]+', re.IGNORECASE)
_REFERENCE = re.compile(r"\[private-url:[0-9a-f]{32}\]")


def _map_strings(value: Any, transform: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, (list, tuple)):
        return [_map_strings(item, transform) for item in value]
    if isinstance(value, dict):
        return {transform(k): _map_strings(v, transform) for k, v in value.items()}
    return value


def redact_urls(value: Any, private: dict[str, str] | None = None) -> Any:
    """Only execution inputs get recoverable references. Reports need no secret copy."""

    def protect(url: str) -> str:
        authority = url.split("://", 1)[1].partition("/")[0]
        if "@" not in authority and "?" not in url and "#" not in url:
            return url
        if private is None:
            return "[REDACTED]"
        reference = f"[private-url:{uuid4().hex}]"
        private[reference] = url
        return reference

    def mask(text: str) -> str:
        # Structured URL fields can contain spaces before HTTP client encoding.
        if _URL.match(text.lstrip()):
            masked = protect(text)
            if masked != text:
                return masked
        return _URL.sub(lambda match: protect(match[0]), text)

    return _map_strings(value, mask)


def restore_urls(snapshot: dict, private: dict[str, str]) -> dict:
    """Resolve only references minted for this job, never a caller-supplied path."""
    return _map_strings(
        snapshot, lambda text: _REFERENCE.sub(lambda m: private.get(m[0], m[0]), text)
    )
