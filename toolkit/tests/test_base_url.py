# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A /v1 base URL gets each call's OpenAI-compatible route; --check counts per-call settings."""

import json

import httpx
import pytest

from cosmos_toolkit.generate_http import openai_url


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://h:8000/v1", "http://h:8000/v1/chat/completions"),
        ("http://h:8000/v1/", "http://h:8000/v1/chat/completions"),
        ("http://h:8000/v1/chat/completions", "http://h:8000/v1/chat/completions"),
        ("https://unit.test/chat", "https://unit.test/chat"),
        ("http://h:8000/v1?tenant=a", "http://h:8000/v1/chat/completions?tenant=a"),
    ],
)
def test_openai_url(endpoint, expected):
    assert openai_url(endpoint, "/chat/completions") == expected


@pytest.fixture
def served(monkeypatch):
    """Answer every route the CLI may call; record the URLs it called."""
    urls = []
    client = httpx.AsyncClient

    def respond(request):
        urls.append(str(request.url))
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "one"}}]})
        if request.url.path.endswith("/images/generations"):
            png = "iVBORw0KGgoAAAAAAAAAAAAAAAAAAAAA"
            return httpx.Response(200, json={"data": [{"b64_json": png}]})
        if request.url.path.endswith("/videos/sync"):
            return httpx.Response(
                200,
                content=b"\x00\x00\x00\x18ftypmp42" + bytes(16),
                headers={"content-type": "video/mp4"},
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    return urls


def test_vlm_base_url(served, invoke):
    reply = invoke(
        "vlm", "execute", "--endpoint", "http://h:8000/v1", "--model", "m", "--prompt", "hi"
    )
    assert reply.exit_code == 0, reply.output
    assert served == ["http://h:8000/v1/chat/completions"]


def test_text2image_base_url(served, invoke, tmp_path):
    out = tmp_path / "image.png"
    reply = invoke(
        "generate",
        "text2image",
        "--endpoint",
        "http://h:8001/v1",
        "--model",
        "m",
        "--prompt",
        "robot",
        "--output",
        str(out),
    )
    assert reply.exit_code == 0, reply.output
    assert served == ["http://h:8001/v1/images/generations"]


def test_video_base_url(served, invoke, tmp_path):
    out = tmp_path / "video.mp4"
    reply = invoke(
        "generate",
        "predict",
        "--endpoint",
        "http://h:8001/v1",
        "--model",
        "m",
        "--prompt",
        "robot",
        "--output",
        str(out),
    )
    assert served == ["http://h:8001/v1/videos/sync"], reply.output


def test_check_counts_per_call_settings(invoke, monkeypatch):
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT", raising=False)
    monkeypatch.delenv("COSMOS_VLM_MODEL", raising=False)
    missing = invoke("vlm", "execute", "--check")
    assert missing.exit_code == 3
    assert "endpoint" in json.loads(missing.output)["result"]["blockers"][0]["message"]
    # --check now reads the endpoint's model list, so the flags' endpoint must answer.
    client = httpx.AsyncClient

    def serve(request):
        assert str(request.url).startswith("http://h:8000/")
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    transport = httpx.MockTransport(serve)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))
    given = invoke("vlm", "execute", "--check", "--endpoint", "http://h:8000/v1", "--model", "m")
    assert given.exit_code == 0, given.output
    assert json.loads(given.output)["result"]["ready"] is True
