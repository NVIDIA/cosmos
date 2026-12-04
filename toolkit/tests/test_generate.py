# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import json
from pathlib import Path

import httpx
import pytest


@pytest.mark.parametrize("remote", [False, True])
def test_image2video(invoke, monkeypatch, runtime, tmp_path, remote):
    image = tmp_path / "original.png"
    image.write_bytes(b"source-image")
    source = "https://media.example/photo.png" if remote else str(image)
    video = b"\x00\x00\x00\x18ftypisom" + bytes(20)

    def serve(req):
        if req.method == "GET":
            assert req.url.host == "media.example" and "authorization" not in req.headers
            return httpx.Response(
                200, content=image.read_bytes(), headers={"Content-Type": "image/png"}
            )
        assert req.url.path == "/v1/videos/sync"
        assert b'name="input_reference"' in req.content and image.read_bytes() in req.content
        assert b'name="fps"\r\n\r\n8' in req.content
        headers = {"Content-Type": "video/mp4", "x-request-id": "r1"}
        return httpx.Response(200, content=video, headers=headers)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "nano")
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "https://model.example/v1/videos/sync")
    flags = ["generate", "image2video", "--image", source, "--prompt", "animate"]
    assert invoke(*flags, "--fps", "6.25").exit_code == 2
    assert not runtime.jobstore.list()
    reply = invoke(*flags, "--fps", "8")
    assert reply.exit_code == 0, reply.output
    data = json.loads(reply.stdout)
    media = data["result"]
    assert Path(media["path"]) == runtime.home / "media" / data["job"]["job_id"] / "video.mp4"
    assert Path(media["path"]).read_bytes() == video and media["request_id"] == "r1"
    assert media["model"] is None
    assert media["effective"]["fps"] is None and "fps" in media["effective"]["not_reported"]


@pytest.mark.parametrize(
    "action,control,with_video",
    [
        ("predict", None, False),
        ("predict", None, True),
        ("transfer", "edge", True),
        ("transfer", "blur", True),
        ("transfer", "wsm", True),
    ],
)
def test_video_actions(invoke, tmp_path, monkeypatch, action, control, with_video):
    from email import policy
    from email.parser import BytesParser

    source = tmp_path / "scene.mp4"
    source.write_bytes(b"source")
    control_path = tmp_path / "control.mp4"
    control_path.write_bytes(b"control")
    args = ["generate", action, "--prompt", "gently tilt", "--num-frames", "17"]
    if with_video:
        args += ["--video", str(source)]
    if control:
        args += ["--control", control, "--resolution", "256"]
    if control == "wsm":
        assert invoke(*args).exit_code == 2
        args += ["--control-video", str(control_path)]

    def serve(req):
        header = f"Content-Type: {req.headers['content-type']}\r\n\r\n".encode()
        parts = BytesParser(policy=policy.default).parsebytes(header + req.content)
        data = {
            p.get_param("name", header="Content-Disposition"): p.get_payload(decode=True)
            for p in parts.iter_parts()
        }
        assert data.pop("model") == b"test" and data.pop("prompt") == b"gently tilt"
        assert data.pop("num_frames") == b"17"
        if with_video:
            assert data.pop("input_reference") == b"source"
        if control:
            options = json.loads(data.pop("extra_params"))
            assert options.pop("resolution") == "256"
            assert options == ({} if control == "wsm" else {control: True})
        if control == "wsm":
            assert (
                data.pop("control_reference") == b"control" and data.pop("control_type") == b"wsm"
            )
        assert not data
        return httpx.Response(
            200, content=b"\x00\x00\x00\x18ftypisom", headers={"Content-Type": "video/mp4"}
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    reply = invoke(*args, "--endpoint", "https://model.example/v1/videos/sync", "--model", "test")
    assert reply.exit_code == 0, reply.output
    assert json.loads(reply.stdout)["result"]["bytes"] == 12


@pytest.mark.parametrize("action", ["predict", "transfer"])
@pytest.mark.parametrize(
    "mime, valid",
    [
        ("application/octet-stream", True),
        (None, True),
        ("video/mp4", True),
        ("application/octet-stream", False),
        ("text/html", False),
        ("video/mp4", False),
    ],
)
def test_video_url_upload(invoke, monkeypatch, runtime, action, mime, valid):
    fixture = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    content = fixture.read_bytes() if valid else b"<html>Media unavailable</html>"
    calls = []

    async def fragments():
        yield content[:5]
        yield content[5:]

    def serve(request):
        calls.append(request.method)
        if request.method == "GET":
            assert "authorization" not in request.headers
            return httpx.Response(
                200, content=fragments(), headers={"Content-Type": mime} if mime else {}
            )
        assert content in request.content
        return httpx.Response(200, content=content, headers={"Content-Type": "video/mp4"})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    url = "https://media.example/source?id=1"
    settings = ["--endpoint", "https://model.example/v1/videos/sync", "--model", "test"]
    reply = invoke("generate", action, "--video", url, "--prompt", "continue", *settings)
    assert calls == (["GET", "POST"] if valid else ["GET"])
    if valid:
        assert reply.exit_code == 0, reply.output
        assert Path(json.loads(reply.stdout)["result"]["path"]).read_bytes() == content
    else:
        assert reply.exit_code == 2 and json.loads(reply.stdout)["error"]["code"] == "invalid_input"
        assert not any(p.is_file() for p in (runtime.home / "media").rglob("*"))
