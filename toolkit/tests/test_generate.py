# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import json
from importlib.metadata import EntryPoint
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import discovery


@pytest.mark.parametrize("remote", [False, True])
def test_image2video(invoke, monkeypatch, runtime, tmp_path, remote):
    entry = EntryPoint("generate", "cosmos_toolkit.generate:Generate", "cosmos.tools")
    monkeypatch.setattr(
        discovery.metadata,
        "entry_points",
        lambda *, group: [entry] if group == "cosmos.tools" else [],
    )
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
        return httpx.Response(
            200, content=video, headers={"Content-Type": "video/mp4", "x-request-id": "r1"}
        )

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
