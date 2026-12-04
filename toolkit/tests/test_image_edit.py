# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json

import httpx
import pytest


@pytest.mark.parametrize("kind", ["inline", "url", "external", "bad-bytes"])
def test_edit_image(kind, invoke, monkeypatch, tmp_path):
    image = tmp_path / "input.jpg"
    image.write_bytes(b"source")
    output = tmp_path / "edited.png"
    output.write_bytes(b"previous")
    png = b"\x89PNG\r\n\x1a\n" + bytes(16)
    calls = []

    def serve(request):
        calls.append(request.url.path)
        assert request.url.host == "model.example"
        if request.method == "GET":
            assert request.url.path == "/assets/output.png"
            return httpx.Response(200, content=png)
        assert "multipart/form-data" in request.headers["content-type"]
        assert b'name="image"' in request.content and b"source" in request.content
        item = {"revised_prompt": "brighter"}
        if kind in {"inline", "bad-bytes"}:
            item["b64_json"] = base64.b64encode(png if kind == "inline" else b"error").decode()
        else:
            item["url"] = "/assets/output.png" if kind == "url" else "https://other.test/img"
        return httpx.Response(200, json={"data": [item]}, headers={"x-request-id": "r"})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    args = [
        "generate",
        "image-edit",
        "--image",
        str(image),
        "--output",
        str(output),
        "--prompt",
        "edit",
        "--endpoint",
        "https://model.example/v1/images/edits",
        "--model",
        "test",
    ]
    assert invoke(*args, "--backend", "openai.video.sync").exit_code == 2
    assert not calls
    reply = invoke(*args)
    if kind in {"external", "bad-bytes"}:
        assert reply.exit_code == 6 and output.read_bytes() == b"previous"
        assert len(calls) == 1
    else:
        assert reply.exit_code == 0, reply.output
        media = json.loads(reply.stdout)["result"]
        assert media["request_id"] == "r" and media["model"] is None
        assert media["mime"] == "image/png" and output.read_bytes() == png
        assert media["effective"]["expanded_prompt"] == "brighter"
