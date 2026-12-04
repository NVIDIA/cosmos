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
        assert req.headers["Authorization"] == "Bearer generate-test-key"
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
    from cosmos_toolkit.runtime import Config

    monkeypatch.setenv("MODEL_TOKEN", "generate-test-key")
    runtime.save(Config(settings={"generate": {"api_key": {"env": "MODEL_TOKEN"}}}))
    flags = ["generate", "image2video", "--image", source, "--prompt", "animate"]
    assert invoke(*flags, "--fps", "6.25").exit_code == 2
    assert not runtime.jobstore.list()
    reply = invoke(*flags, "--fps", "8")
    assert reply.exit_code == 0, reply.output
    assert "generate-test-key" not in reply.stdout
    data = json.loads(reply.stdout)
    media = data["result"]
    assert Path(media["path"]) == runtime.home / "media" / data["job"]["job_id"] / "video.mp4"
    assert Path(media["path"]).read_bytes() == video and media["request_id"] == "r1"
    assert media["model"] is None
    assert media["effective"]["fps"] is None and "fps" in media["effective"]["not_reported"]


def test_generator_rejection_reaches_cli_and_job(invoke, monkeypatch, tmp_path, runtime):
    from cosmos_toolkit.runtime import Config

    image = tmp_path / "input.jpg"
    image.write_bytes(b"input")
    key = "private-test-value"
    key_file = tmp_path / "credential"
    key_file.write_text(key)
    runtime.save(
        Config(
            settings={
                "generate": {
                    "model": "nano",
                    "endpoint": "https://model.test/generate",
                    "api_key": {"file": str(key_file)},
                }
            }
        )
    )
    client = httpx.AsyncClient

    def reject(req):
        assert req.headers["Authorization"] == "Bearer " + key
        return httpx.Response(422, json={"detail": "num_frames must be 4k+1 " + key + "x" * 700})

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reject), **kw)
    )
    assert invoke("generate", "--check").exit_code == 0
    result = invoke("generate", "image2video", "--prompt", "test", "--image", str(image))
    assert result.exit_code == 6, result.output
    d = json.loads(result.stdout)
    details = d["error"]["details"]
    assert details["status"] == 422 and details["message"].startswith(
        "num_frames must be 4k+1 [REDACTED]"
    )
    assert len(details["message"]) == 512 and key not in result.stdout
    assert d["job"]["error"]["details"] == details
    key_file.unlink()
    assert invoke("generate", "--check").exit_code == 3
