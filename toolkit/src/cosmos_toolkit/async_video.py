# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Submit an OpenAI video job once, then poll and download within the Cosmos job deadline."""

import asyncio
from contextlib import asynccontextmanager
from urllib.parse import quote

import httpx

from .backend_errors import backend_error
from .contracts import ToolkitError
from .generate_http import check_status


async def video_job(response, api_key, *, cancellation=False):
    await check_status(response, api_key)
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ToolkitError("backend_error", "Generator returned an invalid video job", 6)
    if not cancellation and (
        data.get("error")
        or data.get("status") in {"failed", "error", "errored", "cancelled", "canceled"}
    ):
        reported = backend_error(response, api_key.get_secret_value() if api_key else "")
        raise ToolkitError(
            reported.code,
            "The backend video job did not complete",
            reported.exit_code,
            details=reported.details,
        )
    return data


@asynccontextmanager
async def open_video(ctx, client, settings, fields, files, headers):
    endpoint = str(settings.endpoint)
    ctx.backend_request()
    if settings.backend in {None, "openai.video.sync"}:
        async with client.stream("POST", endpoint, headers=headers, files=files, data=fields) as r:
            request_id = r.headers.get("x-request-id")
            if request_id:
                ctx.backend_request(request_id)
            yield r, request_id, r.headers.get("x-model"), {}
        return

    auth = {**headers, "Accept": "application/json"}
    job = await video_job(
        await client.post(endpoint, headers=auth, data=fields, files=files), settings.api_key
    )
    job_id = job.get("id")
    if not isinstance(job_id, str) or not job_id or job_id in {".", ".."}:
        raise ToolkitError("backend_error", "Generator did not return a valid video job ID", 6)
    ctx.backend_request(job_id)
    prefix = httpx.URL(endpoint)
    path = prefix.raw_path.split(b"?")[0].rstrip(b"/") + b"/" + quote(job_id, safe="").encode()
    query = b"?" + prefix.query if prefix.query else b""
    url = prefix.copy_with(raw_path=path + query)
    try:
        while job.get("status") not in {"completed", "succeeded", "success"}:
            await asyncio.sleep(1)
            try:
                status = await client.get(url, headers=auth)
            except httpx.TransportError:
                continue
            if status.status_code in {429, 500, 502, 503, 504}:
                continue
            job = await video_job(status, settings.api_key)
            if job.get("id", job_id) != job_id:
                raise ToolkitError("backend_error", "Generator returned a different video job", 6)
    except asyncio.CancelledError:
        # Deletion alone does not confirm a backend abort.
        try:
            async with asyncio.timeout(3):
                reply = await client.delete(url, headers=auth)
                if reply.is_success and (
                    await video_job(reply, settings.api_key, cancellation=True)
                ).get("status") in {"cancelled", "canceled"}:
                    ctx.cancellation_confirmed()
        except (TimeoutError, httpx.HTTPError, ToolkitError):
            pass
        raise
    observed = {"fps": job.get("fps"), "frames": job.get("num_frames")}
    async with client.stream(
        "GET", url.copy_with(raw_path=path + b"/content" + query), headers=headers
    ) as r:
        yield r, job_id, job.get("model"), observed
