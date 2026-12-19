# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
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


def test_coordinate_help_without_configuration_or_side_effects(invoke, runtime, monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Help must not create an HTTP client")

    monkeypatch.setattr(httpx, "AsyncClient", unexpected_request)
    root = invoke("--help")
    assert root.exit_code == 0 and "vlm" in root.output
    result = invoke("vlm", "--help")
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.output.split())
    for hint in (
        "normalized 0-1000",
        "origin is top-left",
        "x increases rightward and y downward",
        "bbox_2d: [x1, y1, x2, y2]",
        "point_2d: [x, y]",
        "x_px = x / 1000 * width",
        "y_px = y / 1000 * height",
        "Example prompt: Return the red object's bounding box",
        "localization accuracy must be checked against the image",
        "https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-reasoning/"
        "references/prompt-guide.md#2d-grounding-and-pointing-coordinate-conventions",
    ):
        assert hint in help_text
    assert "bbox_2d" not in root.output
    assert not runtime.home.exists()


def test_spatial_prompt_is_sent_unchanged(backend, invoke):
    prompt = "Return the red object's bbox_2d and point_2d in normalized 0-1000 coordinates."
    result = invoke("vlm", "--image", "https://unit.test/shapes.png", "--prompt", prompt)
    assert result.exit_code == 0, result.output
    assert backend[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://unit.test/shapes.png"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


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


def test_vlm_execute_alias_reuses_the_direct_job(backend, invoke, runtime):
    args = ("--prompt", "hello", "--idempotency-key", "same-chat")
    direct = invoke("vlm", *args)
    explicit = invoke("vlm", "execute", *args)
    assert direct.exit_code == explicit.exit_code == 0, (direct.output, explicit.output)
    direct_reply = json.loads(direct.stdout)
    explicit_reply = json.loads(explicit.stdout)
    assert explicit_reply["job"]["job_id"] == direct_reply["job"]["job_id"]
    assert explicit_reply["result"] == direct_reply["result"]
    assert len(backend) == 1
    [job] = runtime.jobstore.list()
    assert job.type == "vlm" and job.input["action"] == ""


def test_direct_and_context_chat_share_core_client(backend, read_timeouts, invoke, runtime):
    runtime.save(Config(plugins={"vlm": PluginState(disabled=True)}))
    history = [{"role": "user", "content": "hello"}]
    ctx = Context(runtime)
    assert ctx.vlm is ctx.vlm
    with patch.object(Context, "vlm", new_callable=PropertyMock, return_value=ctx.vlm) as service:
        result = invoke(
            "vlm",
            "--messages",
            json.dumps(history),
            "--timeout",
            "300",
            "--model",
            "override",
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


def test_token_budget_and_seed_reach_the_request(backend, invoke):
    reply = invoke("vlm", "--prompt", "caption", "--max-tokens", "4096", "--seed", "0")
    assert reply.exit_code == 0, reply.output
    assert backend[0]["max_tokens"] == 4096 and backend[0]["seed"] == 0
    assert invoke("vlm", "--prompt", "caption", "--max-tokens", "0").exit_code == 2
    assert len(backend) == 1


def test_default_profile_rejects_explicit_video_fps_before_sending(backend, invoke):
    result = invoke("vlm", "--video", "https://media.example/clip.mp4", "--fps", "4")
    error = json.loads(result.stdout)["error"]
    assert result.exit_code == 2 and error["code"] == "invalid_input"
    assert "--backend vllm" in error["message"] and not backend
    video = {"type": "video_url", "video_url": {"url": "https://media.example/clip.mp4"}}
    history = json.dumps([{"role": "user", "content": [video]}])
    assert invoke("vlm", "--messages", history, "--fps", "4").exit_code == 2 and not backend


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("data", ["data:image/png;base64,YQ%3D%3D", "data:image/png,%61"])
def test_context_media_limits(backend, invoke, tmp_path, monkeypatch, runtime, role, data):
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
    history = [{"role": role, "content": [{"type": "image_url", "image_url": {"url": data}}]}]
    args = ["vlm", "--messages", json.dumps(history), "--video", str(video)]
    video.write_bytes(b"ab")
    assert invoke(*args).exit_code == 0
    encoded = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YWI="}}
    assert backend.pop()["messages"] == [*history, {"role": "user", "content": [encoded]}]
    video.write_bytes(b"abc")
    assert invoke(*args).exit_code == 2
    image.write_bytes(b"abcd")
    result = invoke("vlm", "--image", str(image))
    assert result.exit_code == 2 and "64 MiB" in result.output
    assert invoke("vlm", "--video", "s3://bucket/file.mp4").exit_code == 2
    assert invoke("vlm", "--fps", "4", "--prompt", "hello").exit_code == 2
    assert len(backend) == 1


@pytest.mark.parametrize("profile", ["vllm", "cosmos_reason_nim"])
@pytest.mark.parametrize("source", ["file", "url", "text"])
def test_function_call_round_trip(backend, invoke, profile, source):
    clip = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    url = "https://media.example/clip.mp4" if source == "url" else str(clip)
    tools = [{"type": "function", "function": {"name": "inspect", "parameters": {}}}]
    args = ["vlm", "--backend", profile, "--tools", json.dumps(tools)]
    inputs = ["--prompt", "check"]
    content = [{"type": "text", "text": "check"}]
    if source != "text":
        args.extend(["--fps", "4"])
        inputs.extend(["--video", url])
        content.insert(0, {"type": "video_url", "video_url": {"url": url}})
    first = invoke(*args, *inputs)
    assert first.exit_code == 0 and backend[0]["tools"] == tools
    reply = json.loads(first.stdout)["result"]
    (call,) = reply["tool_calls"]
    assert reply["answer"] is None and call["function"] == {"name": "inspect", "arguments": "{}"}
    suffix = [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "result"},
    ]
    history = [{"role": "user", "content": content}, *suffix]
    second = invoke(*args, "--messages", json.dumps(history))
    assert second.exit_code == 0 and json.loads(second.stdout)["result"]["answer"] == "one"
    expected_sampling = None if source == "text" else {"video": {"fps": 4}}
    assert backend[1].get("media_io_kwargs") == expected_sampling
    assert backend[1] == {**backend[0], "messages": backend[0]["messages"] + suffix}


def test_only_structured_user_media_is_read(backend, runtime, tmp_path):
    image = tmp_path / "render.png"
    image.write_bytes(b"abc")
    block = {"type": "image_url", "image_url": {"url": str(image), "detail": "low"}}
    history = [{"role": role, "content": [block]} for role in ("assistant", "tool", "user")]
    history.append({"role": "user", "content": str(image)})
    asyncio.run(Context(runtime).vlm.chat(messages=history))
    sent = backend[0]["messages"]
    assert sent[:2] == history[:2] and sent[3] == history[3]
    expected = {"url": "data:image/png;base64,YWJj", "detail": "low"}
    assert sent[2]["content"][0]["image_url"] == expected
    assert block["image_url"]["url"] == str(image)


@pytest.mark.parametrize("kind", ["env", "file"])
def test_cli_restores_configured_vlm_key(kind, backend, invoke, runtime, monkeypatch, tmp_path):
    monkeypatch.delenv("COSMOS_VLM_API_KEY")
    if kind == "env":
        monkeypatch.setenv("CUSTOM_VLM_KEY", "test-secret")
        reference = {"env": "CUSTOM_VLM_KEY"}
    else:
        path = tmp_path / "vlm-key"
        path.write_text("test-secret\n")
        reference = {"file": str(path)}
    # A key in config.yaml goes only to the endpoint bound beside it.
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT")
    binding = {"endpoint": "https://unit.test/chat", "api_key": reference}
    runtime.save(Config(settings={"vlm": binding}))
    reply = invoke("vlm", "--prompt", "hello")
    assert reply.exit_code == 0, reply.output
    assert backend and json.loads(reply.stdout)["job"]["status"] == "completed"
    assert "test-secret" not in reply.stdout
