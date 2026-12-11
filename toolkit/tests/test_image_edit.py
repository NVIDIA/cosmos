# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json

import httpx
import pytest


@pytest.fixture
def edit_cli(invoke, monkeypatch, tmp_path):
    image = tmp_path / "input.jpg"
    image.write_bytes(b"source")
    output = tmp_path / "edited.png"
    output.write_bytes(b"previous")
    client = httpx.AsyncClient
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "test-image-key")

    def call(handler, *extra, action="image-edit"):
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
        )
        return invoke(
            "generate",
            action,
            "--image",
            str(image),
            "--prompt",
            "edit",
            "--output",
            str(output),
            "--endpoint",
            "https://model.example/v1/images/edits",
            "--model",
            "test",
            *extra,
        )

    return call, image, output


@pytest.mark.server_record  # each guard refuses before the job's metadata requests too
def test_input_guards(edit_cli):
    call, image, _ = edit_cli

    def forbidden(req):
        pytest.fail("No request expected")

    assert call(forbidden, "--backend", "openai.video.sync").exit_code == 2
    assert call(forbidden, "--backend", "openai.images.edits", action="image2video").exit_code == 2
    assert call(forbidden, "--output", str(image)).exit_code == 2
    assert call(forbidden, "--size", "large").exit_code == 2
    assert call(forbidden, "--size", "").exit_code == 2
    # A refused size comes before the image download as well.
    url = "https://media.example/input.png"
    assert call(forbidden, "--image", url, "--size", "large").exit_code == 2
    assert image.read_bytes() == b"source"


def test_edit_size_tier(edit_cli):
    call, _, _ = edit_cli
    sent = []

    def serve(request):
        sent.append(request.content)
        png = b"\x89PNG\r\n\x1a\n" + bytes(12)
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]})

    reply = call(serve, "--size", "720")
    assert reply.exit_code == 0, reply.output
    assert b'name="size"\r\n\r\n1280x720\r\n' in sent[0]


@pytest.mark.parametrize(
    "kind",
    [
        "inline",
        "url",
        "external",
        "port",
        "userinfo",
        "redirect",
        "missing",
        "bad-bytes",
        "post-400",
        "invalid-json",
        "empty",
        "bad-model",
        "bad-prompt",
    ],
)
def test_edit_image(edit_cli, kind):
    call, _, output = edit_cli
    # A complete 1x1 grayscale PNG.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNo"
        "AAAAggCBd81ytgAAAABJRU5ErkJggg=="
    )
    calls = []

    def serve(request):
        calls.append(request.method)
        assert request.headers["Authorization"] == "Bearer test-image-key"
        assert request.url.host == "model.example"
        if request.method == "GET":
            assert str(request.url) == "https://model.example/assets/output.png"
            if kind == "redirect":
                return httpx.Response(
                    302, headers={"location": "https://elsewhere.example/artifact"}
                )
            if kind == "missing":
                return httpx.Response(404)
            return httpx.Response(200, content=png)
        assert "multipart/form-data" in request.headers["content-type"]
        assert b'name="image"' in request.content and b"source" in request.content
        for field, value in {
            "prompt": "edit",
            "model": "test",
            "response_format": "b64_json",
            "n": "1",
        }.items():
            assert f'name="{field}"\r\n\r\n{value}\r\n'.encode() in request.content
        if kind == "post-400":
            return httpx.Response(400, json={"detail": "bad request"})
        if kind == "invalid-json":
            return httpx.Response(200, content=b"invalid")
        if kind == "empty":
            return httpx.Response(200, json={"data": []})
        item = {"revised_prompt": [] if kind == "bad-prompt" else "brighter"}
        urls = {
            "external": "https://other.test/img",
            "port": "https://model.example:8443/img",
            "userinfo": "https://u@model.example/img",
            "url": "/assets/output.png",
            "missing": "/assets/output.png",
            "redirect": "/assets/output.png",
        }
        if kind in urls:
            item["url"] = urls[kind]
        else:
            item["b64_json"] = base64.b64encode(b"bad" if kind == "bad-bytes" else png).decode()
        return httpx.Response(
            200,
            json={"data": [item], "model": {} if kind == "bad-model" else "actual"},
            headers={"x-request-id": "r"},
        )

    reply = call(serve)
    assert calls == (["POST", "GET"] if kind in {"url", "missing", "redirect"} else ["POST"])
    if kind in {"inline", "url", "bad-model", "bad-prompt"}:
        assert reply.exit_code == 0, reply.output
        media = json.loads(reply.stdout)["result"]
        assert media["request_id"] == "r"
        assert media["model"] == (None if kind == "bad-model" else "actual")
        assert media["mime"] == "image/png" and output.read_bytes() == png
        effective = media["effective"]
        assert effective["expanded_prompt"] == (None if kind == "bad-prompt" else "brighter")
        assert ("expanded_prompt" in effective["not_reported"]) == (kind == "bad-prompt")
    else:
        assert reply.exit_code == 6, reply.output
        result = json.loads(reply.stdout)
        assert result["job"]["status"] == "failed" and result["error"]["code"] == "backend_error"
        assert output.read_bytes() == b"previous"
