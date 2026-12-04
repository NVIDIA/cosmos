# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import base64
import io
import json
from pathlib import Path
from unittest.mock import PropertyMock, patch

import httpx
import pytest

from cosmos_toolkit import Context
from cosmos_toolkit.runtime import Config, PluginState


@pytest.fixture
def read_timeouts():
    return []


@pytest.fixture
def backend(monkeypatch, read_timeouts):
    monkeypatch.delenv("COSMOS_VLM_BACKEND", raising=False)
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://unit.test/chat")
    monkeypatch.setenv("COSMOS_VLM_MODEL", "configured")
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "test-secret")
    monkeypatch.setenv("COSMOS_VLM_TIMEOUT", "45")
    requests = []

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-secret"
        read_timeouts.append(request.extensions["timeout"]["read"])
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


def test_direct_and_context_chat_share_core_client(backend, read_timeouts, invoke, runtime):
    runtime.save(Config(plugins={"vlm": PluginState(disabled=True)}))
    history = [{"role": "user", "content": "hello"}]
    ctx = Context(runtime)
    assert ctx.vlm is ctx.vlm
    with patch.object(Context, "vlm", new_callable=PropertyMock, return_value=ctx.vlm) as service:
        result = invoke(
            "vlm", "--messages", json.dumps(history), "--timeout", "300", "--model", "override"
        )
        assert result.exit_code == 0 and json.loads(result.stdout)["result"]["answer"] == "one"
        service.assert_called_once_with()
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
    assert read_timeouts == [300, 45]


def test_cli_error_details_and_discovery(backend, invoke, monkeypatch):
    tools = json.loads(invoke("--describe").stdout)["result"]["tools"]
    assert [t["plugin"] for t in tools if t["name"] == "vlm"] == [None]
    assert invoke("vlm").exit_code == 2
    monkeypatch.delenv("COSMOS_VLM_MODEL")
    response = invoke("vlm", "--prompt", "hi", "--model", "reject")
    assert response.exit_code == 6
    assert json.loads(response.stdout)["error"]["details"] == {
        "status": 400,
        "message": "reduce the prompt [REDACTED]",
    }
    assert "test-secret" not in response.output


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


@pytest.mark.parametrize("profile,fps", [("openai", None), ("vllm", 4), ("cosmos_reason_nim", 4)])
@pytest.mark.parametrize("local", [True, False])
def test_video_inputs(backend, read_timeouts, invoke, tmp_path, local, profile, fps):
    url = "https://media.example/clip.mp4?version=1"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"abc")
    source = str(clip) if local else url
    settings = ["--backend", profile, "--timeout", "300", "--model", "video-model"]
    if fps is not None:
        settings.extend(["--fps", str(fps)])
    result = invoke("vlm", "--video", source, *settings)
    assert result.exit_code == 0, result.output
    reply = json.loads(result.stdout)["result"]
    assert reply["requested_fps"] == fps and reply["effective"]["fps"] is None
    block = {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,YWJj" if local else url},
    }
    if fps is None:
        assert "media_io_kwargs" not in backend[0]
    else:
        assert backend[0]["media_io_kwargs"] == {"video": {"fps": 4}}
    assert backend[0]["messages"] == [{"role": "user", "content": [block]}]
    assert backend[0]["model"] == "video-model" and read_timeouts == [300]


def test_default_profile_rejects_explicit_video_fps_before_sending(backend, invoke):
    result = invoke("vlm", "--video", "https://media.example/clip.mp4", "--fps", "4")
    error = json.loads(result.stdout)["error"]
    assert result.exit_code == 2 and error["code"] == "invalid_input"
    assert "--backend vllm" in error["message"] and not backend
    video = {"type": "video_url", "video_url": {"url": "https://media.example/clip.mp4"}}
    history = [{"role": "user", "content": [video]}]
    assert invoke("vlm", "--messages", json.dumps(history), "--fps", "4").exit_code == 2
    assert not backend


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


@pytest.mark.parametrize("profile", ["vllm", "cosmos_reason_nim"])
def test_video_fps_and_function_tools_share_request(backend, invoke, profile):
    video = "https://media.example/clip.mp4"
    tools = [{"type": "function", "function": {"name": "inspect_scene"}}]
    result = invoke(
        "vlm", "--backend", profile, "--video", video, "--fps", "4", "--tools", json.dumps(tools)
    )
    assert result.exit_code == 0, result.output
    (request,) = backend
    assert request["messages"][0]["content"] == [{"type": "video_url", "video_url": {"url": video}}]
    assert request["media_io_kwargs"] == {"video": {"fps": 4}}
    assert request["tools"] == tools


@pytest.mark.parametrize(
    "profile,source",
    [
        ("openai", "text"),
        ("vllm", "url"),
        ("cosmos_reason_nim", "url"),
        ("vllm", "file"),
        ("cosmos_reason_nim", "file"),
        ("openai", "sampled"),
        ("vllm", "sampled"),
        ("cosmos_reason_nim", "sampled"),
    ],
)
def test_function_call_round_trip(invoke, monkeypatch, profile, source):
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
    prefix = [{"role": "system", "content": "Inspect the scene."}]
    args = ["vlm", "--backend", profile]
    inputs = ["--messages", json.dumps(prefix), "--prompt", "check"]
    clip = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    url = "https://media.example/clip.mp4"
    if source != "text":
        inputs += ["--video", url if source == "url" else str(clip), "--fps", "4"]
    if source == "sampled":
        pytest.importorskip("av")
        pytest.importorskip("PIL.Image")
        inputs.append("--sample-locally")
    first = invoke(*args, *inputs, "--tools", json.dumps(tools))
    assert first.exit_code == 0 and requests[0]["tools"] == tools
    reply = json.loads(first.stdout)["result"]
    assert reply["answer"] is None and reply["tool_calls"] == [call]
    suffix = [
        {"role": "assistant", "tool_calls": reply["tool_calls"]},
        {"role": "tool", "tool_call_id": "one", "content": "result"},
    ]
    if source in {"file", "sampled"}:
        second = invoke(*args, *inputs, "--messages-after", json.dumps(suffix))
    else:
        content = [{"type": "text", "text": "check"}]
        if source == "url":
            content.insert(0, {"type": "video_url", "video_url": {"url": url}})
            args += ["--fps", "4"]
        history = [*prefix, {"role": "user", "content": content}, *suffix]
        second = invoke(*args, "--messages", json.dumps(history))
    assert second.exit_code == 0, second.output
    assert requests[1]["messages"] == requests[0]["messages"] + suffix
    if source == "sampled":
        observed = json.loads(second.stdout)["result"]["effective"]
        for field in ("sent_frame_indices", "sent_timestamps"):
            assert observed[field] == reply["effective"][field] and observed[field]
        assert "media_io_kwargs" not in requests[1]
    elif source != "text":
        assert (
            requests[1]["media_io_kwargs"]
            == requests[0]["media_io_kwargs"]
            == {"video": {"fps": 4}}
        )
        assert json.loads(second.stdout)["result"]["requested_fps"] == 4
    assert json.loads(second.stdout)["result"]["answer"] == "finished"


@pytest.mark.parametrize("profile", ["openai", "vllm", "cosmos_reason_nim"])
def test_sampled_frames_match_request_order(backend, invoke, profile):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("av")
    clip = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    tools = [{"type": "function", "function": {"name": "inspect_scene"}}]
    result = invoke(
        "vlm",
        "--backend",
        profile,
        "--video",
        str(clip),
        "--fps",
        "4",
        "--sample-locally",
        "--tools",
        json.dumps(tools),
        "--prompt",
        "Describe.",
    )
    assert result.exit_code == 0, result.output
    observed = json.loads(result.stdout)["result"]["effective"]
    indices, times = list(range(0, 50, 6)), [n / 4 for n in range(9)]
    assert observed["sent_frame_indices"] == indices and observed["sent_timestamps"] == times
    assert observed["fps"] is None and "media_io_kwargs" not in backend[0]
    assert backend[0]["tools"] == tools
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
