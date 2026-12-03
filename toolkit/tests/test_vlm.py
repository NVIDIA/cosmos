# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json
from importlib import metadata
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import Empty, Tool

ROOT = Path(__file__).resolve().parents[2]
CLIP = Path("assets/demos/mp4/physics_newton_cradle.mp4")
DEMO_REVISION = "0eab578a8935e26aa41c2b7dc9f5ab00f790a037"
VIDEO_URL = f"https://raw.githubusercontent.com/NVIDIA/cosmos/{DEMO_REVISION}/{CLIP}"


@pytest.fixture
def vlm(monkeypatch):
    src = str(ROOT / "toolkit/plugins/vlm/src")
    monkeypatch.syspath_prepend(src)
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", src)
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://backend.example/v1/chat/completions")
    monkeypatch.setenv("COSMOS_VLM_MODEL", "video-reasoner")
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "test-only")


@pytest.mark.parametrize("local", [True, False], ids=["local-mp4", "https-url"])
def test_video_question(vlm, invoke, monkeypatch, local):
    def backend(request):
        assert str(request.url) == "https://backend.example/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-only"
        body = json.loads(request.content)
        assert body["model"] == "video-reasoner"
        (message,) = body["messages"]
        video, question = message["content"]
        assert message["role"] == "user" and question == {"type": "text", "text": "What moves?"}
        assert video["type"] == "video_url" and video["fps"] == 4
        reference = video["video_url"]["url"]
        if local:
            prefix, payload = reference.split(",", 1)
            assert prefix == "data:video/mp4;base64"
            assert base64.b64decode(payload) == (ROOT / CLIP).read_bytes()
        else:
            assert reference == VIDEO_URL
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Mock answer"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 31, "completion_tokens": 5},
                "effective": {"frame_count": 2, "timestamps": [0, 1]} if local else {},
            },
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(backend), **kw)
    )
    result = invoke(
        "vlm",
        "--video",
        str(ROOT / CLIP) if local else VIDEO_URL,
        "--prompt",
        "What moves?",
        "--fps",
        "4",
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["result"]
    assert data["answer"] == "Mock answer" and data["requested_fps"] == 4
    assert data["effective"] == {
        "frame_count": 2 if local else None,
        "timestamps": [0, 1] if local else None,
        "fps": None,
        "input_tokens": 31,
        "output_tokens": 5,
        "finish_reason": "stop",
        "not_reported": ["fps"] if local else ["frame_count", "fps", "timestamps"],
        "sent_frame_indices": None,
        "sent_timestamps": None,
    }


@pytest.fixture
def capture(vlm, monkeypatch):
    requests = []
    reply = {"content": "ok"}

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": reply}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    return requests, reply


class Caption(Tool):
    name = "caption"
    summary = "Caption a video"

    class Input(Empty):
        video: str

    class Output(Empty):
        caption: str

    async def execute(self, ctx, inputs, settings):
        reply = await ctx.vlm.chat(video=inputs.video, prompt="Describe the motion.")
        return self.Output(caption=reply.answer)


@pytest.fixture
def caption_tool(monkeypatch):
    entry = metadata.EntryPoint(name="caption", value=f"{__name__}:Caption", group="cosmos.tools")
    monkeypatch.setattr(
        metadata, "entry_points", lambda *, group: [entry] if group == entry.group else []
    )


def test_registered_tool_uses_vlm(caption_tool, capture, invoke):
    result = invoke("caption", "--video", VIDEO_URL)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["result"] == {"caption": "ok"}
    (body,) = capture[0]
    assert body["model"] == "video-reasoner"
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": VIDEO_URL}},
                {"type": "text", "text": "Describe the motion."},
            ],
        }
    ]


def test_registered_tool_respects_disabled_vlm(caption_tool, capture, invoke):
    assert invoke("plugin", "disable", "--name", "vlm").exit_code == 0
    result = invoke("caption", "--video", VIDEO_URL)
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "disabled"
    assert not capture[0]


def test_direct_vlm_uses_cli_settings(capture, invoke, monkeypatch):
    monkeypatch.delenv("COSMOS_VLM_MODEL")
    result = invoke("vlm", "--model", "cli-model", "--prompt", "What moves?")
    assert result.exit_code == 0, result.output
    assert capture[0][0]["model"] == "cli-model"


def test_text_and_tool_call_round_trip(capture, invoke):
    requests, reply = capture
    fn = {"name": "lookup", "parameters": {"type": "object"}}
    calls = [
        {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    ]
    reply.update(content=None, tool_calls=calls)
    result = invoke(
        "vlm",
        "--prompt",
        "What is next?",
        "--tools",
        json.dumps([{"type": "function", "function": fn}]),
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["result"]
    assert data["answer"] is None and data["tool_calls"] == calls
    assert requests == [
        {
            "model": "video-reasoner",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "What is next?"}]}],
            "tools": [{"type": "function", "function": fn}],
        }
    ]
    history = [
        *requests[0]["messages"],
        {"role": "assistant", **reply},
        {"role": "tool", "tool_call_id": "call_1", "content": "done"},
    ]
    result = invoke("vlm", "--json", json.dumps({"messages": history}))
    assert result.exit_code == 0
    assert requests[1]["messages"] == history


@pytest.mark.parametrize("local", [True, False])
def test_image_input(capture, invoke, local, tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"image fixture")
    reference = str(image) if local else "https://example.org/frame.png"
    result = invoke("vlm", "--image", reference, "--prompt", "Describe it")
    assert result.exit_code == 0, result.output
    expected = "data:image/png;base64,aW1hZ2UgZml4dHVyZQ==" if local else reference
    assert capture[0][0]["messages"][0]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": expected},
    }


@pytest.mark.parametrize("backend", ["vllm", "cosmos_reason_nim"])
def test_video_extension(capture, invoke, backend):
    result = invoke(
        "vlm", "--backend", backend, "--video", VIDEO_URL, "--prompt", "Describe", "--fps", "4"
    )
    assert result.exit_code == 0, result.output
    body = capture[0][0]
    assert body["media_io_kwargs"] == {"video": {"fps": 4}}
    assert "fps" not in body["messages"][0]["content"][0]


def test_local_sampling_reports_frames_sent(capture, invoke):
    pytest.importorskip("av")
    pytest.importorskip("PIL")
    result = invoke(
        "vlm", "--video", str(ROOT / CLIP), "--sample-locally", "--fps", "4", "--prompt", "Describe"
    )
    assert result.exit_code == 0, result.output
    effective = json.loads(result.stdout)["result"]["effective"]
    assert effective["sent_frame_indices"] == list(range(0, 50, 6))
    assert effective["sent_timestamps"] == [i / 4 for i in range(9)]
    assert effective["frame_count"] is None and effective["fps"] is None
    blocks = capture[0][0]["messages"][0]["content"]
    assert len([b for b in blocks if b["type"] == "image_url"]) == 9
    assert all(
        b["image_url"]["url"].startswith("data:image/jpeg;base64,")
        for b in blocks
        if b["type"] == "image_url"
    )


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--video", VIDEO_URL, "--fps", "6.25"],
        ["--video", "file://private.invalid/fixture"],
        ["--video", VIDEO_URL, "--sample-locally", "--fps", "4"],
    ],
)
def test_invalid_input_never_reaches_model(capture, invoke, args):
    result = invoke("vlm", *args)
    assert result.exit_code == 2
    assert capture[0] == []
    assert "private.invalid" not in result.output and "test-only" not in result.output
