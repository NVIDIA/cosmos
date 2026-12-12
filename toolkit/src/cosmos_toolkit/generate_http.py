# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Authentication and error handling for generation endpoints."""

import httpx
from pydantic import SecretStr

from .backend_errors import backend_error


def openai_url(endpoint: object, route: str) -> str:
    """Add the OpenAI-compatible route to a base URL ending in /v1; keep any other URL as given."""
    url = httpx.URL(str(endpoint))
    path = url.path.rstrip("/")
    return str(url.copy_with(path=path + route)) if path.endswith("/v1") else str(endpoint)


def endpoint_headers(accept: str, api_key: SecretStr | None) -> dict[str, str]:
    headers = {"Accept": accept}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
    return headers


async def check_status(response: httpx.Response, api_key: SecretStr | None) -> None:
    if response.is_success:
        return
    # Video downloads are streamed. Read a bounded error body only on rejection.
    data = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=8192):
        data.extend(chunk)
        if len(data) >= 65536:
            break
    report = httpx.Response(response.status_code, content=bytes(data))
    key = api_key.get_secret_value() if api_key else ""
    raise backend_error(report, key, service="Generator")
