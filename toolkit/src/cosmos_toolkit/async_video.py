# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Submit an OpenAI video job once, then poll and download within the Cosmos job deadline."""

import asyncio
from asyncio import sleep
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from sys import float_info
from typing import Any
from urllib.parse import quote

import httpx

from .backend_errors import backend_error
from .contracts import Context, ToolkitError
from .generate_http import check_status, openai_url

# vLLM-Omni can wait for engine abort (2 s by default), then task cleanup
# (abort + 2 s). Allow for both waits and the HTTP round trip after cancellation.
_CANCEL_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class VideoContext(Context):
    """Optional access to the provider report for one async video generation."""

    on_completed: Callable[[dict[str, Any]], None] | None = None


def job_data(response):
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def check_job(response, job, api_key):
    if job.get("status") in ("failed", "error", "errored", "cancelled", "canceled"):
        reported = backend_error(response, api_key.get_secret_value() if api_key else "")
        raise ToolkitError(
            reported.code,
            "The backend video job did not complete",
            reported.exit_code,
            details=reported.details,
        )


def retry_after(response):
    value = response.headers.get("Retry-After", "")
    try:
        if value.isascii() and value.isdigit():
            return int(value)
        return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0


async def poll_job(ctx, client, url, job_id, settings, job):
    delay = interval = 1
    while job.get("status") not in ("completed", "succeeded", "success"):
        await sleep(delay)
        interval = min(interval + 1, 10)
        delay = interval
        try:
            response = await client.get(url, headers={"Accept": "application/json"})
        except httpx.TransportError:
            ctx.observe("poll_error", {"reason": "transport"}, "poll:transport")
            continue
        delay = max(interval, retry_after(response))
        # Once accepted, only a status for this job can establish its outcome.
        if response.status_code != 200:
            ctx.observe(
                "poll_error", {"status": response.status_code}, f"poll:{response.status_code}"
            )
            continue
        polled = job_data(response)
        if polled.get("id", job_id) != job_id:
            ctx.observe("poll_error", {"status": 200, "reason": "wrong_job"}, "poll:wrong_job")
            continue
        if not isinstance(polled.get("status"), str):
            ctx.observe(
                "poll_error", {"status": 200, "reason": "invalid_status"}, "poll:invalid_status"
            )
            continue
        check_job(response, polled, settings.api_key)
        job = polled
    return job


async def cancel_job(ctx, client, url, job_id):
    try:
        async with asyncio.timeout(_CANCEL_TIMEOUT_SECONDS):
            reply = await client.delete(url, headers={"Accept": "application/json"})
            if not reply.is_success:
                return
            data = job_data(reply)
            cancelled = (
                data.get("status") in ("cancelled", "canceled") and data.get("id", job_id) == job_id
            )
            deleted = data.get("deleted") is True and data.get("id") == job_id
            if cancelled or deleted:
                ctx.cancellation_confirmed()
    except (TimeoutError, httpx.HTTPError):
        pass


@asynccontextmanager
async def open_video(ctx, client, settings, fields, files):
    synchronous = settings.backend in {None, "openai.video.sync"}
    endpoint = openai_url(settings.endpoint, "/videos/sync" if synchronous else "/videos")
    ctx.backend_request()
    if synchronous:
        async with client.stream("POST", endpoint, files=files, data=fields) as response:
            request_id = response.headers.get("x-request-id")
            if request_id:
                ctx.backend_request(request_id)
            yield response, request_id, response.headers.get("x-model"), {}
        return

    response = await client.post(
        endpoint, headers={"Accept": "application/json"}, data=fields, files=files
    )
    await check_status(response, settings.api_key)
    job = job_data(response)
    if job.get("error"):
        raise backend_error(
            response,
            settings.api_key.get_secret_value() if settings.api_key else "",
            service="Generator",
        )
    check_job(response, job, settings.api_key)
    job_id = job.get("id")
    if not isinstance(job_id, str) or not job_id or job_id in {".", ".."}:
        raise ToolkitError("backend_error", "Generator did not return a valid video job ID", 6)
    ctx.backend_request(job_id)
    prefix = httpx.URL(endpoint)
    path = prefix.raw_path.split(b"?")[0].rstrip(b"/") + b"/" + quote(job_id, safe="").encode()
    query = b"?" + prefix.query if prefix.query else b""
    url = prefix.copy_with(raw_path=path + query)
    try:
        job = await poll_job(ctx, client, url, job_id, settings, job)
    except asyncio.CancelledError:
        await cancel_job(ctx, client, url, job_id)
        raise

    # A completed artifact is usable even when the provider's optional metadata is malformed.
    def reported(key, *types):
        value = job.get(key)
        return value if type(value) in types else None

    fps = reported("fps", float, int)
    observed = {
        "fps": fps if fps is not None and 0 < fps <= float_info.max else None,
        "frames": reported("num_frames", int),
        "seed": reported("seed", int),
        "resolution": reported("size", str),
    }
    model = reported("model", str)
    if isinstance(ctx, VideoContext) and ctx.on_completed is not None:
        ctx.on_completed(job)
    async with client.stream("GET", url.copy_with(raw_path=path + b"/content" + query)) as content:
        yield content, job_id, model, observed
