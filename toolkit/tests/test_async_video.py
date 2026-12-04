# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
from unittest.mock import Mock

import httpx
import pytest

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.async_video import open_video
from cosmos_toolkit.generate import Settings


async def submit(ctx, serve):
    settings = Settings(
        endpoint="https://model.test/v1/videos", model="nano", backend="openai.video.async"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        async with open_video(ctx, client, settings, {}, {}, {}) as result:
            response, job_id, model, effective = result
            return await response.aread(), job_id, model, effective


def test_transient_poll_does_not_resubmit(monkeypatch):
    calls = []

    async def immediate(_):
        return None

    def serve(request):
        calls.append((request.method, request.url.path))
        if len(calls) == 1:
            return httpx.Response(201, json={"id": "job-1", "status": "queued"})
        if len(calls) == 2:
            return httpx.Response(503)
        if len(calls) == 3:
            return httpx.Response(
                200,
                json={"status": "completed", "model": "actual", "num_frames": 9, "size": "800x600"},
            )
        return httpx.Response(200, content=b"video")

    monkeypatch.setattr(asyncio, "sleep", immediate)
    ctx = Mock()
    assert asyncio.run(submit(ctx, serve)) == (
        b"video",
        "job-1",
        "actual",
        {"fps": None, "frames": 9},
    )
    assert calls == [
        ("POST", "/v1/videos"),
        ("GET", "/v1/videos/job-1"),
        ("GET", "/v1/videos/job-1"),
        ("GET", "/v1/videos/job-1/content"),
    ]
    assert ctx.backend_request.call_args.args == ("job-1",)


@pytest.mark.parametrize(
    "reply,confirmed", [({"deleted": True}, False), ({"id": "j", "status": "cancelled"}, True)]
)
def test_deadline_only_confirms_explicit_cancel(reply, confirmed):
    ctx = Mock()

    def serve(request):
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        assert request.method == "DELETE"
        return httpx.Response(200, json=reply)

    async def run():
        async with asyncio.timeout(0.025):
            await submit(ctx, serve)

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert ctx.cancellation_confirmed.called == confirmed


def test_failed_backend_job_preserves_poll_reason(monkeypatch):
    async def immediate(_):
        return None

    def serve(request):
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        return httpx.Response(
            200, json={"status": "failed", "error": {"message": "Invalid frame count"}}
        )

    monkeypatch.setattr(asyncio, "sleep", immediate)
    with pytest.raises(ToolkitError) as caught:
        asyncio.run(submit(Mock(), serve))
    assert caught.value.details == {"status": 200, "message": "Invalid frame count"}
