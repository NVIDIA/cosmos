# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep signed media links usable in single-user jobs while protecting URL credentials."""

import re
from itertools import count
from typing import Any
from urllib.parse import parse_qsl, unquote, unquote_plus

_URL = re.compile(r'https?://[^\s<>"]+', re.IGNORECASE)
# A gateway can echo either an absolute URL or just the HTTP request target.
_QUERY_VALUE = re.compile(r'([?&][^?&=#\s<>"]+=)([^&#\s<>"]+)')


_GATEWAY_KEYS = {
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


def _credential_forms(value: str) -> set[str]:
    return {value, unquote(value), unquote_plus(value)}


def gateway_credentials(endpoint: str) -> set[str]:
    """Collect both wire and decoded forms since gateways may echo either one."""
    values = set()
    query = endpoint.partition("?")[2].partition("#")[0]
    for part in query.split("&"):
        key, _, value = part.partition("=")
        if value and unquote_plus(key).lower() in _GATEWAY_KEYS:
            values.update(_credential_forms(value))
    return values


def signed_endpoint(value: Any) -> bool:
    """Distinguish a gateway credential from ordinary options such as api-version."""
    return (
        isinstance(value, str)
        and value.lower().startswith(("https://", "http://"))
        and bool(gateway_credentials(value))
    )


def redact_gateway_echoes(message: str, secrets: set[str]) -> str:
    """Match query values even when a gateway re-encodes the rejected URL."""

    def protect(match: re.Match[str]) -> str:
        field, value = match.groups()
        # Markdown and punctuation can follow the token. Match the whole secret
        # first, since punctuation can also be part of the credential itself.
        for decoded in _credential_forms(value):
            for secret in secrets:
                if not decoded.startswith(secret):
                    continue
                suffix = decoded[len(secret) :]
                if not suffix or not suffix[0].isalnum():
                    return field + "[REDACTED]"
        return match[0]

    return _QUERY_VALUE.sub(protect, message)


def _protect(url: str) -> str:
    address, _, query = url.partition("?")
    # A path can contain spaces, but an email in the following prose is not userinfo.
    authority = re.split(r"[\s/#]", address.split("://", 1)[1], maxsplit=1)[0]
    if "@" in authority or any(
        key.lower() in {"api_key", "api-key", "apikey", "password"} for key, _ in parse_qsl(query)
    ):
        return "[REDACTED]"
    return url


def redact_credentials(value: Any) -> Any:
    if isinstance(value, str):
        # A structured URL may have unescaped spaces in its path. Check it whole
        # before scanning individual URLs embedded in a longer message.
        if value.lstrip().lower().startswith(("http://", "https://")) and _protect(value) != value:
            return "[REDACTED]"
        return _URL.sub(lambda match: _protect(match[0]), value)
    if isinstance(value, (list, tuple)):
        return type(value)(redact_credentials(item) for item in value)
    if isinstance(value, dict):
        # A plugin may index records by URL. Keep each entry, including literal
        # placeholder keys supplied by the plugin. Never stringify integer keys.
        result = {}
        placeholders = (f"[REDACTED {i}]" for i in count(1))
        for key, item in value.items():
            if isinstance(key, str) and redact_credentials(key) != key:
                key = next(name for name in placeholders if name not in value)
            result[key] = redact_credentials(item)
        return result
    return value
