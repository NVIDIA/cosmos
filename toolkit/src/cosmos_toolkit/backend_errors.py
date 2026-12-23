# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Translate model endpoint rejections into bounded and redacted CLI errors."""

import json

import httpx

from .contracts import ToolkitError
from .job_urls import gateway_credentials, redact_gateway_echoes


def backend_error(
    response: httpx.Response, key: str, *, service: str = "Model", content: bytes | None = None
) -> ToolkitError:
    try:
        body = response.json() if content is None else json.loads(content)
    except ValueError:
        body = None
    report = body.get("error", body) if isinstance(body, dict) else None
    reason = ""
    if isinstance(report, dict):
        reason = str(report.get("code", ""))
        report = report.get("message") or report.get("detail")
    if isinstance(report, list):
        # FastAPI validation entries may also include the full user input.
        report = "; ".join(
            entry["msg"]
            for entry in report
            if isinstance(entry, dict) and isinstance(entry.get("msg"), str)
        )
    message = report if isinstance(report, str) else ""
    normalized = (reason + " " + message).lower().replace("_", "").replace(" ", "")
    capacity = (
        response.status_code in {413, 429, 503}
        or "outofmemory" in normalized
        or reason.strip().lower() == "oom"
        or message.strip().lower() == "oom"
    )
    details = {"status": response.status_code}
    if message:
        # Only the model request supplies secrets. Media links in job history stay usable.
        try:
            secrets = gateway_credentials(str(response.request.url))
        except RuntimeError:  # A synthetic response may have no associated request.
            secrets = set()
        if key:
            secrets.add(key)
        if secrets:
            message = redact_gateway_echoes(message, secrets)
        for secret in sorted(secrets, key=len, reverse=True):
            message = message.replace(secret, "[REDACTED]")
        details["message"] = message[:512]
    return ToolkitError(
        "capacity" if capacity else "backend_error",
        f"{service} returned HTTP {response.status_code}",
        7 if capacity else 6,
        details=details,
    )
