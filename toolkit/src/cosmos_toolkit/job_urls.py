# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep signed media links usable in single-user jobs while protecting URL credentials."""

import re
from typing import Any
from urllib.parse import parse_qsl

_URL = re.compile(r'https?://[^\s<>"]+', re.IGNORECASE)


def signed_endpoint(value: Any) -> bool:
    """Distinguish a gateway credential from ordinary options such as api-version."""
    if not isinstance(value, str) or not value.lower().startswith(("https://", "http://")):
        return False
    credentials = {
        "token",
        "access_token",
        "key",
        "api_key",
        "api-key",
        "apikey",
        "password",
        "sig",
        "signature",
        "x-amz-signature",
        "x-goog-signature",
    }
    return any(name.lower() in credentials for name, _ in parse_qsl(value.partition("?")[2]))


def _protect(match: re.Match[str]) -> str:
    url = match[0]
    address, _, query = url.partition("?")
    authority = re.split(r"[/#]", address.split("://", 1)[1], maxsplit=1)[0]
    if "@" in authority or any(
        key.lower() in {"api_key", "api-key", "apikey", "password"} for key, _ in parse_qsl(query)
    ):
        return "[REDACTED]"
    return url


def redact_credentials(value: Any) -> Any:
    if isinstance(value, str):
        return _URL.sub(_protect, value)
    if isinstance(value, (list, tuple)):
        return type(value)(redact_credentials(item) for item in value)
    if isinstance(value, dict):
        return {k: redact_credentials(v) for k, v in value.items()}
    return value
