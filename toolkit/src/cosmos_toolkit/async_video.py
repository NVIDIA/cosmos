# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Submit an OpenAI video job once, then poll and download within the Cosmos job deadline."""

import asyncio
from asyncio import sleep
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import httpx

from .backend_errors import backend_error
from .contracts import ToolkitError
from .generate_http import check_status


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


async def poll_job(client, url, job_id, settings, job):
    delay = interval = 1
    while job.get("status") not in ("completed", "succeeded", "success"):
        await sleep(delay)
        interval = min(interval + 1, 10)
        delay = interval
        try:
            response = await client.get(url, headers={"Accept": "application/json"})
        except httpx.TransportError:
            continue
        delay = max(interval, retry_after(response))
        # Once accepted, only a status for this job can establish its outcome.
        if response.status_code != 200:
            continue
        polled = job_data(response)
        if polled.get("id", job_id) != job_id or not isinstance(polled.get("status"), str):
            continue
        check_job(response, polled, settings.api_key)
        job = polled
    return job


@asynccontextmanager
async def open_video(ctx, client, settings, fields, files):
    endpoint = str(settings.endpoint)
    ctx.backend_request()
    if settings.backend in {None, "openai.video.sync"}:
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
        job = await poll_job(client, url, job_id, settings, job)
    except asyncio.CancelledError:
        # Sending DELETE is not proof that this particular job stopped.
        try:
            async with asyncio.timeout(3):
                reply = await client.delete(url, headers={"Accept": "application/json"})
                data = job_data(reply)
                if (
                    reply.is_success
                    and data.get("id", job_id) == job_id
                    and data.get("status") in ("cancelled", "canceled")
                ):
                    ctx.cancellation_confirmed()
        except (TimeoutError, httpx.HTTPError):
            pass
        raise
    observed = {
        "fps": job.get("fps"),
        "frames": job.get("num_frames"),
        "seed": job.get("seed"),
        "resolution": job.get("size"),
    }
    async with client.stream("GET", url.copy_with(raw_path=path + b"/content" + query)) as content:
        yield content, job_id, job.get("model"), observed
