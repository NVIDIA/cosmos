# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import json
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import async_video

MP4 = b"\0\0\0\x18ftypisom" + bytes(20)


@pytest.fixture
def video_cli(invoke, monkeypatch, tmp_path):
    image = tmp_path / "source.png"
    image.write_bytes(b"image")
    client = httpx.AsyncClient
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "async-test-key")

    def call(handler, *extra):
        def serve(request):
            assert request.headers["Authorization"] == "Bearer async-test-key"
            is_content = request.url.path.endswith("/content")
            assert request.headers["Accept"] == ("video/mp4" if is_content else "application/json")
            return handler(request)

        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
        )
        return invoke(
            "generate",
            "image2video",
            "--image",
            str(image),
            "--prompt",
            "animate",
            "--backend",
            "openai.video.async",
            "--endpoint",
            "https://model.test/v1/videos",
            "--model",
            "requested",
            *extra,
        )

    return call


@pytest.fixture
def delays(monkeypatch):
    recorded = []

    async def sleep(seconds):
        recorded.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(async_video, "sleep", sleep)
    return recorded


def test_poll_recovery_and_completed_metadata(video_cli, delays):
    responses = iter(
        [
            httpx.Response(201, json={"id": "j", "status": "queued"}),
            httpx.Response(404),
            httpx.Response(401),
            httpx.Response(200, content=b"invalid"),
            httpx.Response(200, json={"id": "other", "status": "failed"}),
            httpx.Response(503),
            httpx.Response(429, headers={"Retry-After": "60"}),
            httpx.Response(
                200,
                json={
                    "id": "j",
                    "status": "completed",
                    "model": "actual",
                    "num_frames": 9,
                    "fps": 12,
                    "seed": 42,
                    "size": "800x600",
                },
            ),
            httpx.Response(200, content=MP4, headers={"Content-Type": "video/mp4"}),
        ]
    )
    calls = []

    def serve(request):
        calls.append((request.method, request.url.path))
        return next(responses)

    reply = video_cli(serve, "--seed", "7", "--size", "640x480")
    assert reply.exit_code == 0, reply.output
    result = json.loads(reply.stdout)["result"]
    assert result["request_id"] == "j" and result["model"] == "actual"
    assert Path(result["path"]).read_bytes() == MP4
    assert result["effective"] == {
        "seed": 42,
        "resolution": "800x600",
        "frames": 9,
        "fps": 12,
        "expanded_prompt": None,
        "sample_args": None,
        "not_reported": ["sample_args", "expanded_prompt"],
    }
    assert calls == [
        ("POST", "/v1/videos"),
        *[("GET", "/v1/videos/j")] * 7,
        ("GET", "/v1/videos/j/content"),
    ]
    assert delays == [1, 2, 3, 4, 5, 6, 60]


@pytest.mark.parametrize(
    ("case", "code"),
    [("reject", 6), ("throttled", 7), ("oom", 7), ("invalid-mp4", 6), ("wrong-mime", 6)],
)
def test_backend_errors(video_cli, delays, tmp_path, case, code):
    output = tmp_path / "edited.mp4"
    output.write_bytes(b"previous")

    def serve(request):
        if request.method == "POST":
            if case in {"reject", "throttled"}:
                return httpx.Response(
                    429 if case == "throttled" else 422, json={"detail": "rejected"}
                )
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        if case == "oom":
            return httpx.Response(
                200, json={"status": "failed", "error": {"message": "out of memory"}}
            )
        if request.url.path.endswith("/content"):
            return httpx.Response(
                200,
                content=b"bad" if case == "invalid-mp4" else MP4,
                headers={"Content-Type": "text/plain" if case == "wrong-mime" else "video/mp4"},
            )
        return httpx.Response(200, json={"status": "completed"})

    reply = video_cli(serve, "--output", str(output))
    assert reply.exit_code == code, reply.output
    error = json.loads(reply.stdout)["error"]
    assert error["code"] == ("capacity" if code == 7 else "backend_error")
    if case == "oom":
        assert error["details"] == {"status": 200, "message": "out of memory"}
    assert output.read_bytes() == b"previous"


def test_poll_404_until_deadline_is_unknown(video_cli, monkeypatch, runtime):
    calls = []

    async def quick_poll(_):
        await asyncio.sleep(0.005)

    monkeypatch.setattr(async_video, "sleep", quick_poll)

    def serve(request):
        calls.append(request.method)
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        return httpx.Response(404)

    reply = video_cli(serve, "--timeout", "0.15")
    assert reply.exit_code == 9, reply.output
    job = json.loads(reply.stdout)["job"]
    assert job["status"] == runtime.jobstore.get(job["job_id"]).status == "unknown"
    assert calls.count("POST") == 1 and "GET" in calls


@pytest.mark.parametrize(
    ("cancellation", "status"),
    [
        ({"status": "cancelled", "id": "j"}, "failed"),
        ({"status": "canceled"}, "failed"),
        ({"status": "cancelled", "id": "other"}, "unknown"),
        ({"deleted": True}, "unknown"),
    ],
)
def test_deadline_confirms_only_the_accepted_job(video_cli, cancellation, status):
    methods = []

    def serve(request):
        methods.append(request.method)
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        assert request.method == "DELETE" and request.url.path == "/v1/videos/j"
        return httpx.Response(200, json=cancellation)

    reply = video_cli(serve, "--timeout", "0.15")
    assert reply.exit_code == 9, reply.output
    assert json.loads(reply.stdout)["job"]["status"] == status
    assert methods == ["POST", "DELETE"]
