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
        message = {"content": "one"}
        if data.get("tools") and data["messages"][-1]["role"] == "user":
            function = {"name": data["tools"][0]["function"]["name"], "arguments": "{}"}
            message = {"tool_calls": [{"id": "one", "type": "function", "function": function}]}
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": "stop"}]}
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
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    assert invoke("vlm", "--image", str(image), "--video", str(video)).exit_code == 2
    image.write_bytes(b"abcd")
    result = invoke("vlm", "--image", str(image))
    assert result.exit_code == 2 and "64 MiB" in result.output
    assert invoke("vlm", "--video", "s3://bucket/file.mp4").exit_code == 2
    assert invoke("vlm", "--fps", "4", "--prompt", "hello").exit_code == 2
    assert len(backend) == 1


@pytest.mark.parametrize("profile", ["vllm", "cosmos_reason_nim"])
@pytest.mark.parametrize("source", ["file", "url", "text", "sampled"])
def test_function_call_round_trip(backend, invoke, profile, source):
    clip = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    url = "https://media.example/clip.mp4" if source == "url" else str(clip)
    args = ["vlm", "--backend", profile]
    inputs = ["--prompt", "check"]
    content = [{"type": "text", "text": "check"}]
    if source != "text":
        args.extend(["--fps", "4"])
        inputs.extend(["--video", url])
        content.insert(0, {"type": "video_url", "video_url": {"url": url}})
    tools = [{"type": "function", "function": {"name": "inspect_scene", "parameters": {}}}]
    if source == "sampled":
        pytest.importorskip("av")
        pytest.importorskip("PIL.Image")
        args.append("--sample-locally")
    first = invoke(*args, *inputs, "--tools", json.dumps(tools))
    assert first.exit_code == 0 and backend[0]["tools"] == tools
    reply = json.loads(first.stdout)["result"]
    (call,) = reply["tool_calls"]
    assert reply["answer"] is None and call["function"] == {
        "name": "inspect_scene",
        "arguments": "{}",
    }
    suffix = [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "result"},
    ]
    second = invoke(
        *args, "--messages", json.dumps([{"role": "user", "content": content}, *suffix])
    )
    assert second.exit_code == 0 and json.loads(second.stdout)["result"]["answer"] == "one"
    assert backend[1]["messages"] == backend[0]["messages"] + suffix
    if source == "sampled":
        observed = json.loads(second.stdout)["result"]["effective"]
        for field in ("sent_frame_indices", "sent_timestamps"):
            assert observed[field] == reply["effective"][field] and observed[field]
        assert "media_io_kwargs" not in backend[1]
    elif source != "text":
        assert (
            backend[0]["media_io_kwargs"] == backend[1]["media_io_kwargs"] == {"video": {"fps": 4}}
        )
        assert json.loads(second.stdout)["result"]["requested_fps"] == 4


def test_only_structured_user_media_is_read(backend, runtime, tmp_path):
    image = tmp_path / "render.png"
    image.write_bytes(b"abc")
    block = {"type": "image_url", "image_url": {"url": str(image), "detail": "low"}}
    history = [{"role": role, "content": [block]} for role in ("assistant", "tool", "user")]
    history.append({"role": "user", "content": str(image)})
    asyncio.run(Context(runtime).vlm.chat(messages=history))
    sent = backend[0]["messages"]
    assert sent[:2] == history[:2] and sent[3] == history[3]
    assert sent[2]["content"][0]["image_url"] == {
        "url": "data:image/png;base64,YWJj",
        "detail": "low",
    }
    assert block["image_url"]["url"] == str(image)


@pytest.mark.parametrize("data", ["data:image/png;base64,YQ%3D%3D", "data:image/png,%61"])
def test_inline_budget_is_shared_across_history_and_shorthand(
    backend, invoke, tmp_path, monkeypatch, data
):
    from cosmos_toolkit import media

    monkeypatch.setattr(media, "MAX_INLINE_BYTES", 3)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"ab")
    image = {"type": "image_url", "image_url": {"url": data}}
    remote = {"type": "video_url", "video_url": {"url": "https://example.test/a.mp4"}}
    history = [{"role": "user", "content": [image, remote]}]
    args = ["vlm", "--messages", json.dumps(history), "--video", str(clip)]
    assert invoke(*args).exit_code == 0 and backend[0]["messages"][:1] == history
    clip.write_bytes(b"abc")
    assert invoke(*args).exit_code == 2 and len(backend) == 1


@pytest.mark.parametrize("profile", ["openai", "vllm", "cosmos_reason_nim"])
def test_sampled_frames_match_request_order(backend, invoke, profile):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("av")
    clip = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    tools = [{"type": "function", "function": {"name": "inspect_scene"}}]
    video = {"type": "video_url", "video_url": {"url": str(clip)}}
    text = {"type": "text", "text": "Describe."}
    history = [{"role": "user", "content": "Inspect."}, {"role": "user", "content": [video, text]}]
    flags = ["--backend", profile, "--fps", "4", "--sample-locally", "--tools", json.dumps(tools)]
    result = invoke("vlm", *flags, "--messages", json.dumps(history))
    assert result.exit_code == 0, result.output
    observed = json.loads(result.stdout)["result"]["effective"]
    indices, times = list(range(0, 50, 6)), [n / 4 for n in range(9)]
    assert observed["sent_frame_indices"] == indices and observed["sent_timestamps"] == times
    assert observed["fps"] is None and "media_io_kwargs" not in backend[0]
    assert backend[0]["tools"] == tools
    assert backend[0]["messages"][0] == history[0]
    blocks = backend[0]["messages"][1]["content"]
    assert len(blocks) == 2 * len(indices) + 1 and blocks[-1] == text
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
    block = {"type": "video_url", "video_url": {"url": "other.mp4"}}
    history = [{"role": "user", "content": [block]}]
    flags = ["--sample-locally", "--fps", "4", "--video", "one.mp4"]
    result = invoke("vlm", *flags, "--messages", json.dumps(history))
    assert result.exit_code == 2 and "exactly one" in result.output
    assert not backend


def test_sampled_and_inline_media_share_budget(backend, invoke, monkeypatch):
    from cosmos_toolkit import media, video_processing

    frame = video_processing.Sample(0, 0.0, b"ab")
    monkeypatch.setattr(video_processing, "sample_frames", lambda path, fps: iter([frame]))
    monkeypatch.setattr(media, "MAX_INLINE_BYTES", 2)
    flags = ["--video", "clip.mp4", "--fps", "1", "--sample-locally"]
    result = invoke("vlm", *flags, "--image", "data:image/png,x")
    assert result.exit_code == 2 and "64 MiB" in result.output and not backend
    remote = {"type": "video_url", "video_url": {"url": "https://media.example/second.mp4"}}
    history = [{"role": "user", "content": [remote]}]
    result = invoke("vlm", *flags, "--backend", "vllm", "--messages", json.dumps(history))
    assert result.exit_code == 0 and backend[0]["messages"][:1] == history
    assert backend[0]["media_io_kwargs"] == {"video": {"fps": 1}}
