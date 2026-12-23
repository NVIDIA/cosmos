# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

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
            httpx.ConnectError("poll unavailable"),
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
        response = next(responses)
        if isinstance(response, httpx.ConnectError):
            raise response
        return response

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
        *[("GET", "/v1/videos/j")] * 8,
        ("GET", "/v1/videos/j/content"),
    ]
    assert delays == [1, 2, 3, 4, 5, 6, 7, 60]
    observations = json.loads(reply.stdout)["job"]["observations"]
    assert [o["data"] for o in observations if o["record_type"] == "poll_error"] == [
        {"reason": "transport"},
        {"status": 404},
        {"status": 401},
        {"status": 200, "reason": "invalid_status"},
        {"status": 200, "reason": "wrong_job"},
        {"status": 503},
        {"status": 429},
    ]


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("reject", 6),
        ("accepted-error", 6),
        ("throttled", 7),
        ("oom", 7),
        ("invalid-mp4", 6),
        ("wrong-mime", 6),
    ],
)
def test_backend_errors(video_cli, delays, tmp_path, case, code):
    output = tmp_path / "edited.mp4"
    output.write_bytes(b"previous")

    def serve(request):
        if request.method == "POST":
            if case == "accepted-error":
                return httpx.Response(200, json={"error": {"message": "invalid settings"}})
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
    if case == "accepted-error":
        assert error["details"] == {"status": 200, "message": "invalid settings"}
    assert output.read_bytes() == b"previous"


def test_poll_404_until_deadline_is_unknown(
    video_cli, monkeypatch, runtime, expire_deadline, invoke
):
    calls = []

    async def quick_poll(seconds):
        if calls.count("GET") == 2:
            await expire_deadline(seconds)

    monkeypatch.setattr(async_video, "sleep", quick_poll)

    def serve(request):
        calls.append(request.method)
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        return httpx.Response(404)

    reply = video_cli(serve, "--timeout", "60")
    assert reply.exit_code == 9, reply.output
    job = json.loads(reply.stdout)["job"]
    assert job["status"] == runtime.jobstore.get(job["job_id"]).status == "unknown"
    assert calls.count("POST") == 1 and calls.count("GET") == 2
    record = json.loads(invoke("jobs", "get", job["job_id"]).stdout)["result"]
    assert [o["data"] for o in record["observations"] if o["record_type"] == "poll_error"] == [
        {"status": 404}
    ]


def test_retry_after_http_date():
    response = httpx.Response(429, headers={"Retry-After": "Sat, 05 Dec 2026 01:00:45 GMT"})
    with patch.object(async_video, "datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 5, 1, 0, tzinfo=UTC)
        assert async_video.retry_after(response) == 45


def test_completed_video_preserves_artifact_with_invalid_metadata(video_cli):
    def serve(request):
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "id": "j",
                    "status": "completed",
                    "seed": "x",
                    "fps": 0,
                    "size": {},
                    "num_frames": 9,
                    "model": {},
                },
            )
        assert request.url.path.endswith("/content")
        return httpx.Response(200, content=MP4, headers={"Content-Type": "video/mp4"})

    reply = video_cli(serve, "--seed", "7")
    assert reply.exit_code == 0, reply.output
    result = json.loads(reply.stdout)["result"]
    effective = result["effective"]
    assert Path(result["path"]).read_bytes() == MP4
    assert result["model"] is None and effective["frames"] == 9
    assert effective["seed"] is None and effective["resolution"] is None
    assert effective["fps"] is None
    assert {"seed", "resolution", "fps"} <= set(effective["not_reported"])


@pytest.mark.parametrize(
    ("reply_status", "body", "status"),
    [
        (200, {"status": "cancelled", "id": "j"}, "failed"),
        (200, {"status": "canceled"}, "failed"),
        (200, {"status": "cancelled", "id": "other"}, "unknown"),
        (200, {"id": "j", "object": "video.deleted", "deleted": True}, "failed"),
        (200, {"id": "other", "deleted": True}, "unknown"),
        (200, {"deleted": True}, "unknown"),
        (200, {"id": "j", "deleted": 1}, "unknown"),
        (409, {"id": "j", "status": "cancelled"}, "unknown"),
        (None, None, "unknown"),
    ],
)
def test_deadline_confirms_only_the_accepted_job(
    video_cli, monkeypatch, expire_deadline, reply_status, body, status
):
    monkeypatch.setattr(async_video, "sleep", expire_deadline)
    methods = []

    def serve(request):
        methods.append(request.method)
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        assert request.method == "DELETE" and request.url.path == "/v1/videos/j"
        if reply_status is None:
            raise httpx.ConnectError("connection lost", request=request)
        return httpx.Response(reply_status, json=body)

    reply = video_cli(serve, "--timeout", "60")
    assert reply.exit_code == 9, reply.output
    assert json.loads(reply.stdout)["job"]["status"] == status
    assert methods == ["POST", "DELETE"]


def test_jobs_cancel_during_poll(video_cli, runtime, invoke, monkeypatch):
    calls = []

    async def request_cancel(_):
        job = runtime.jobstore.list()[0]
        assert invoke("jobs", "cancel", job.job_id).exit_code == 0
        await asyncio.Future()

    monkeypatch.setattr(async_video, "sleep", request_cancel)

    def serve(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(201, json={"id": "j", "status": "queued"})
        return httpx.Response(200, json={"id": "j", "deleted": True, "object": "video.deleted"})

    reply = video_cli(serve, "--timeout", "60")
    assert reply.exit_code == 130, reply.output
    assert json.loads(reply.stdout)["job"]["status"] == "cancelled"
    assert calls == [("POST", "/v1/videos"), ("DELETE", "/v1/videos/j")]


@pytest.mark.parametrize("mode", ["immediate", "polled", "failed", "sync", "nim"])
def test_generate_video_completion_callback(mode, runtime, tmp_path, delays, monkeypatch):
    import base64
    from unittest.mock import Mock

    from cosmos_toolkit import Context, ToolkitError
    from cosmos_toolkit.generate import Predict, Settings, generate_video

    backend = {"sync": "openai.video.sync", "nim": "nim"}.get(mode, "openai.video.async")
    settings = Settings(endpoint="https://model.test/v1", model="fixture", backend=backend)
    inputs = Predict(prompt="test", output=tmp_path / "out.mp4")
    completed = {"id": "j1", "status": "completed", "num_frames": 17, "model": "fixture"}

    def serve(request):
        if mode == "nim":
            return httpx.Response(200, json={"b64_video": base64.b64encode(MP4).decode()})
        if mode == "sync" or request.url.path.endswith("/content"):
            return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})
        if mode == "failed":
            return httpx.Response(200, json={"id": "j1", "status": "failed", "error": "rejected"})
        if mode == "polled" and request.method == "POST":
            return httpx.Response(202, json={"id": "j1", "status": "queued"})
        return httpx.Response(200, json=completed)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    seen = []

    def completed_report(job):
        seen.append(job.copy())
        job.pop("num_frames")
        job.pop("model")

    assert not hasattr(Context(runtime), "on_video_completed")
    ctx = async_video.VideoContext(runtime, Mock(), on_completed=completed_report)
    call = generate_video(ctx, inputs, settings)
    if mode == "failed":
        with pytest.raises(ToolkitError):
            asyncio.run(call)
    else:
        video = asyncio.run(call)
        assert Path(video.path).read_bytes() == MP4
        if mode in ("immediate", "polled"):
            assert video.effective.frames == 17 and video.model == "fixture"
    assert seen == ([completed] if mode in ("immediate", "polled") else [])
    assert bool(delays) == (mode == "polled")
