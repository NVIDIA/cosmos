# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import base64
import io
import json
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import Context
from cosmos_toolkit.runtime import Config, PluginState


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.delenv("COSMOS_VLM_BACKEND", raising=False)
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://unit.test/chat")
    monkeypatch.setenv("COSMOS_VLM_MODEL", "configured")
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "test-secret")
    requests = []

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-secret"
        data = json.loads(request.content)
        requests.append(data)
        if data["model"] == "reject":
            return httpx.Response(400, json={"detail": "reduce the prompt test-secret"})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "one"}, "finish_reason": "stop"}]}
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    return requests


def test_direct_and_context_chat_share_core_client(backend, invoke, runtime):
    runtime.save(Config(plugins={"vlm": PluginState(disabled=True)}))
    history = [{"role": "user", "content": "hello"}]
    result = invoke("vlm", "--messages", json.dumps(history), "--model", "override")
    assert result.exit_code == 0 and json.loads(result.stdout)["result"]["answer"] == "one"
    ctx = Context(runtime)
    assert ctx.vlm is ctx.vlm
    reply = asyncio.run(ctx.vlm.chat(messages=history))
    assert reply.answer == "one" and reply.effective.finish_reason == "stop"
    assert reply.effective.not_reported == [
        "frame_count",
        "fps",
        "timestamps",
        "input_tokens",
        "output_tokens",
    ]
    assert backend == [{"model": m, "messages": history} for m in ("override", "configured")]


def test_cli_error_details_and_discovery(backend, invoke):
    tools = json.loads(invoke("--describe").stdout)["result"]["tools"]
    assert [t["plugin"] for t in tools if t["name"] == "vlm"] == [None]
    response = invoke("vlm", "--prompt", "hi", "--model", "reject")
    assert response.exit_code == 6
    assert json.loads(response.stdout)["error"]["details"] == {
        "status": 400,
        "message": "reduce the prompt [REDACTED]",
    }
    assert "test-secret" not in response.output
    assert invoke("vlm").exit_code == 2


def test_external_tool_can_call_vlm(backend, invoke, disk):
    module = disk / "__init__.py"
    module.write_text(
        module.read_text().replace(
            "settings.prefix + inputs.text * inputs.count",
            "(await ctx.vlm.chat(prompt=inputs.text)).answer",
        )
    )
    result = invoke("echo", "--text", "hello")
    assert result.exit_code == 0 and json.loads(result.stdout)["result"] == {"text": "one"}
    assert backend[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]


@pytest.mark.parametrize("profile", ["openai", "vllm", "cosmos_reason_nim"])
@pytest.mark.parametrize("local", [True, False])
def test_video_inputs(backend, invoke, tmp_path, local, profile):
    url = "https://media.example/clip.mp4?version=1"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"abc")
    result = invoke(
        "vlm", "--video", str(clip) if local else url, "--backend", profile, "--fps", "4"
    )
    assert result.exit_code == 0, result.output
    reply = json.loads(result.stdout)["result"]
    assert reply["requested_fps"] == 4 and reply["effective"]["fps"] is None
    block = {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,YWJj" if local else url},
    }
    if profile == "openai":
        block["fps"] = 4
        assert "media_io_kwargs" not in backend[0]
    else:
        assert backend[0]["media_io_kwargs"] == {"video": {"fps": 4}}
    assert backend[0]["messages"] == [{"role": "user", "content": [block]}]


def test_context_media_limits(backend, invoke, tmp_path, monkeypatch, runtime):
    ctx = Context(runtime)
    monkeypatch.setattr(ctx.media, "MAX_INLINE_BYTES", 3)
    image = tmp_path / "frame.png"
    image.write_bytes(b"abc")
    asyncio.run(ctx.vlm.chat(image=str(image)))
    assert backend[0]["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}
    ]
    image.write_bytes(b"abcd")
    result = invoke("vlm", "--image", str(image))
    assert result.exit_code == 2 and "64 MiB" in result.output
    assert invoke("vlm", "--video", "s3://bucket/file.mp4").exit_code == 2
    assert invoke("vlm", "--fps", "4", "--prompt", "hello").exit_code == 2
    assert len(backend) == 1


def test_function_call_round_trip(invoke, monkeypatch):
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://unit.test/chat")
    monkeypatch.setenv("COSMOS_VLM_MODEL", "test")
    tools = [
        {
            "type": "function",
            "function": {"name": "inspect_scene", "parameters": {"type": "object"}},
        }
    ]
    call = {
        "type": "function",
        "id": "one",
        "function": {"name": "inspect_scene", "arguments": "{}"},
    }
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        message = (
            {"tool_calls": [call], "content": None}
            if len(requests) == 1
            else {"content": "finished"}
        )
        return httpx.Response(200, json={"choices": [{"message": message}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    first = invoke("vlm", "--prompt", "check", "--tools", json.dumps(tools))
    assert first.exit_code == 0 and requests[0]["tools"] == tools
    reply = json.loads(first.stdout)["result"]
    assert reply["answer"] is None and reply["tool_calls"] == [call]
    history = [
        *requests[0]["messages"],
        {"role": "assistant", "tool_calls": reply["tool_calls"]},
        {"role": "tool", "tool_call_id": "one", "content": "result"},
    ]
    second = invoke("vlm", "--messages", json.dumps(history))
    assert second.exit_code == 0 and requests[1]["messages"] == history
    assert json.loads(second.stdout)["result"]["answer"] == "finished"


def test_sampled_frames_match_request_order(backend, invoke):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("av")
    clip = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    result = invoke(
        "vlm",
        "--backend",
        "vllm",
        "--video",
        str(clip),
        "--fps",
        "4",
        "--sample-locally",
        "--prompt",
        "Describe.",
    )
    assert result.exit_code == 0, result.output
    observed = json.loads(result.stdout)["result"]["effective"]
    indices, times = list(range(0, 50, 6)), [n / 4 for n in range(9)]
    assert observed["sent_frame_indices"] == indices and observed["sent_timestamps"] == times
    assert observed["fps"] is None and "media_io_kwargs" not in backend[0]
    blocks = backend[0]["messages"][0]["content"]
    assert len(blocks) == 2 * len(indices) + 1 and blocks[-1] == {
        "type": "text",
        "text": "Describe.",
    }
    for n, (idx, seconds) in enumerate(zip(indices, times, strict=True)):
        assert blocks[2 * n] == {"type": "text", "text": f"Frame {idx} at {seconds:.6f} s"}
        block = blocks[2 * n + 1]
        prefix, data = block["image_url"]["url"].split(",", 1)
        assert block["type"] == "image_url" and prefix == "data:image/jpeg;base64"
        with image.open(io.BytesIO(base64.b64decode(data, validate=True))) as frame:
            assert frame.format == "JPEG" and frame.size == (832, 480)
            frame.verify()


def test_invalid_sampling_is_rejected_before_request(backend, invoke, tmp_path, monkeypatch):
    from cosmos_toolkit import video_processing

    monkeypatch.setattr(video_processing, "sample_frames", lambda path, fps: iter(()))
    for source, flags in [
        (str(tmp_path / "v.mp4"), []),
        ("https://media.example/v.mp4", ["--fps", "4"]),
        (str(tmp_path / "empty.mp4"), ["--fps", "4"]),
    ]:
        assert invoke("vlm", "--video", source, "--sample-locally", *flags).exit_code == 2
    assert not backend
