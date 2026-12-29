# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import base64
import json
import subprocess
import tomllib
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from packaging.requirements import Requirement

from cosmos_toolkit import ToolkitError, discovery
from cosmos_toolkit.cli import cli


def test_video_requires_compatible_toolkit():
    root = Path(__file__).resolve().parents[2] / "plugins/video"
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    deps = (Requirement(item) for item in project["dependencies"])
    toolkit = next(dep for dep in deps if dep.name == "cosmos-toolkit")
    manifest = discovery.read_manifest(root / "src/cosmos_video/cosmos-plugin.toml")
    assert "0.1.0" not in toolkit.specifier
    assert "0.1.1" not in toolkit.specifier
    assert "0.1.2" not in toolkit.specifier
    assert "0.1.3" in toolkit.specifier
    assert toolkit.specifier == manifest.requires_toolkit


@pytest.mark.parametrize("old", ["0.1.0", "0.1.1", "0.1.2"])
def test_video_rejects_old_toolkit_before_chat(monkeypatch, invoke, old):
    monkeypatch.setattr(discovery, "__version__", old)
    reply = invoke("video", "chat", "--video", "input.mp4", "--fps", "4", "--prompt", "What moves?")
    assert reply.exit_code == 3, reply.output
    error = json.loads(reply.stdout)["error"]
    assert error["code"] == "incompatible"
    assert ">=0.1.3" in error["message"]


async def frames(path, fps):
    from cosmos_video.sampling import sample_frames_async

    return [frame async for frame in sample_frames_async(path, fps)]


@pytest.mark.parametrize("program", ["ffmpeg", "ffprobe"])
@pytest.mark.parametrize("found", ["unavailable", "3.4"])
def test_dependency(monkeypatch, tmp_path, program, found):
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("ffmpeg", "ffprobe"):
        if name == program and found == "unavailable":
            continue
        binary = tmp_path / name
        version = found if name == program else "4.4"
        binary.write_text(f"#!/bin/sh\necho '{name} version {version}'\n")
        binary.chmod(0o755)
    with pytest.raises(ToolkitError, match=rf"{program} requires 4.4.*{found}") as error:
        asyncio.run(frames("missing.mp4", 4))
    assert error.value.exit_code == 3


def test_invalid_media(tmp_path, system_ffmpeg):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"invalid")
    with pytest.raises(ToolkitError, match="Could not decode") as error:
        asyncio.run(frames(path, 4))
    assert error.value.exit_code == 2
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", ""))
        audio.writeframes(bytes(800))
    with pytest.raises(ToolkitError, match="no video frames") as error:
        asyncio.run(frames(path, 4))
    assert error.value.exit_code == 2


@pytest.mark.parametrize("filename", ["clip.ts", "without-extension"])
def test_chat_decodes_mpeg_ts(video_chat, tmp_path, system_ffmpeg, filename):
    invoke, post = video_chat
    source = Path(__file__).with_name("rotated-vfr.mp4")
    clip = tmp_path / filename
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            source,
            "-c:v",
            "mpeg2video",
            "-r",
            "10",
            "-f",
            "mpegts",
            clip,
        ],
        check=True,
    )
    reply = invoke("--video", str(clip), "--fps", "1")
    assert reply.exit_code == 0, reply.output
    assert json.loads(reply.stdout)["result"]["effective"]["sent_frame_indices"] == [0]
    post.assert_awaited_once()
    blocks = post.await_args.kwargs["json"]["messages"][0]["content"]
    assert blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.fixture
def video_chat(monkeypatch, tmp_path):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COSMOS_VLM_MODEL", "test")
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://example.test/v1/chat/completions")
    response = httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    post = AsyncMock(return_value=response)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    def invoke(*args):
        return CliRunner().invoke(cli, ["video", "chat", *args])

    return invoke, post


def test_chat_forwards_generation_controls_but_samples_locally(video_chat, system_ffmpeg):
    invoke, post = video_chat
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    result = invoke("--video", str(clip), "--fps", "4", "--seed", "0", "--max-tokens", "64")
    assert result.exit_code == 0, result.output
    request = post.await_args.kwargs["json"]
    assert request["seed"] == 0 and request["max_tokens"] == 64
    assert "media_io_kwargs" not in request


def test_chat_sends_rotated_frames_then_local_image(video_chat, tmp_path, system_ffmpeg):
    invoke, post = video_chat
    image = tmp_path / "still.png"
    image.write_bytes(b"abc")
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    text = {"type": "text", "text": "Inspect the colors"}
    content = [
        text,
        {"type": "video_url", "video_url": {"url": str(clip)}},
        {"type": "image_url", "image_url": {"url": str(image)}},
    ]
    earlier = [{"role": "user", "content": "Ready?"}, {"role": "assistant", "content": "Yes"}]
    history = [*earlier, {"role": "user", "content": content}]
    tool = {"type": "function", "function": {"name": "inspect_scene"}}
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "inspect_scene", "arguments": "{}"},
    }
    post.return_value = httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})
    result = invoke("--messages", json.dumps(history), "--tools", json.dumps([tool]), "--fps", "4")
    assert result.exit_code == 0, result.output
    post.assert_awaited_once()
    request = post.await_args.kwargs["json"]
    assert "media_io_kwargs" not in request
    assert request["tools"] == [tool] and request["messages"][:-1] == earlier
    before, first, jpeg0, second, jpeg2, still = request["messages"][-1]["content"]
    assert before == text
    assert first == {"type": "text", "text": "Frame 0 at 0.000000 s"}
    assert second == {"type": "text", "text": "Frame 2 at 0.600000 s"}
    probe = ["ffprobe", "-v", "error", "-f", "image2", "-show_entries", "stream=width,height"]
    jpeg = tmp_path / "frame.jpg"
    for frame, channel in ((jpeg0, 0), (jpeg2, 2)):
        mime, payload = frame["image_url"]["url"].split(",", 1)
        assert frame["type"] == "image_url" and mime == "data:image/jpeg;base64"
        jpeg.write_bytes(base64.b64decode(payload, validate=True))
        assert subprocess.check_output([*probe, "-of", "csv=p=0", jpeg]).strip() == b"64,96"
        rgb = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                jpeg,
                "-vf",
                "scale=1:1",
                "-pix_fmt",
                "rgb24",
                "-c:v",
                "rawvideo",
                "-f",
                "image2pipe",
                "-",
            ]
        )
        assert len(rgb) == 3 and rgb[channel] > 180 and sum(rgb) - rgb[channel] < 60
    assert still == {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}
    output = json.loads(result.stdout)["result"]
    assert output["answer"] is None and output["tool_calls"] == [call]
    effective = output["effective"]
    assert effective["sent_frame_indices"] == [0, 2] and effective["sent_timestamps"] == [0, 0.6]


@pytest.mark.parametrize(
    "extra,error",
    [
        ([], "Invalid input fields: fps"),
        (["--fps", "4"], "Supply exactly one video and use a local path"),
        (["--fps", "4", "--video", "local.mp4"], "Supply exactly one video and use a local path"),
    ],
)
def test_chat_rejects_invalid_request_before_calling_model(video_chat, extra, error):
    invoke, post = video_chat
    url = "https://example.test/clip.mp4" if extra else "local.mp4"
    history = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}}]}]
    result = invoke("--messages", json.dumps(history), *extra)
    assert result.exit_code == 2
    detail = json.loads(result.stdout)["error"]
    assert detail["code"] == "invalid_input" and detail["message"] == error
    post.assert_not_awaited()


def test_video_check_probes_both_programs_without_creating_job(video_chat, monkeypatch, tmp_path):
    from cosmos_toolkit.runtime import Runtime

    invoke, post = video_chat
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("ffmpeg", "ffprobe"):
        exe = tmp_path / name
        exe.write_text(f"#!/bin/sh\necho '{name} version 5.1.2'\n")
        exe.chmod(0o755)
    models = httpx.Response(200, json={"data": [{"id": "test"}]})
    get = AsyncMock(return_value=models)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    result = invoke("--check")
    report = json.loads(result.stdout)["result"]
    get.assert_awaited_once()
    assert (
        report["ready"] and report["versions"]["ffmpeg"] == report["versions"]["ffprobe"] == "5.1.2"
    )
    assert report["capabilities"]["chat"] is True
    (tmp_path / "ffprobe").unlink()
    result = invoke("--check")
    report = json.loads(result.stdout)["result"]
    assert result.exit_code == 3 and "ffprobe" in report["blockers"][0]["message"]
    assert report["capabilities"]["chat"] is False
    post.assert_not_awaited()
    assert not Runtime().jobstore.list()


def test_chat_timeout_before_probe_start(video_chat, expire_deadline, monkeypatch, tmp_path):
    from cosmos_video import sampling

    monkeypatch.setattr(sampling, "version_async", expire_deadline)
    capture = AsyncMock()
    monkeypatch.setattr(sampling, "capture", capture)
    invoke, post = video_chat
    clip = tmp_path / "clip.mp4"
    clip.touch()
    result = invoke("--video", str(clip), "--fps", "2", "--timeout", "30")
    assert result.exit_code == 9, result.output
    job = json.loads(result.stdout)["job"]
    assert job["status"] == "failed"
    assert not any(o["record_type"] == "dispatch" for o in job["observations"])
    capture.assert_not_awaited()
    post.assert_not_awaited()


def test_chat_timeout_stops_ffprobe_before_model_dispatch(video_chat, expiring_probe, tmp_path):
    invoke, post = video_chat
    clip = tmp_path / "clip.mp4"
    clip.touch()
    result = invoke("--video", str(clip), "--fps", "2", "--timeout", "30")
    assert result.exit_code == 9, result.output
    job = json.loads(result.stdout)["job"]
    assert job["status"] == "failed"
    assert not any(o["record_type"] == "dispatch" for o in job["observations"])
    (probe,) = expiring_probe
    assert probe.returncode is not None and probe.returncode < 0
    post.assert_not_awaited()


def test_fractional_start_selects_non_keyframe_one_second_later(system_ffmpeg):
    # 24 FPS, first PTS 1280 at 1/15360 s per tick. Frame 24 is a P frame.
    path = Path(__file__).with_name("fractional-start.mp4")
    sampled = asyncio.run(frames(path, 1))
    assert [(i, t) for i, t, _ in sampled] == [(0, 0.0), (24, 1.0)]
    # Select by decode order in an independent pass, without a timestamp seek.
    expected = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            "select=eq(n\\,24)",
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-f",
            "image2pipe",
            "pipe:1",
        ]
    )
    assert sampled[1][2] == expected != sampled[0][2]


def test_sampling_rejects_backward_timestamps_before_decoding():
    from cosmos_video.sampling import frame_commands

    report = {
        "streams": [{"time_base": "1/1"}],
        "format": {},
        "frames": [{"best_effort_timestamp": pts} for pts in (0, 1, 2, 0, 1, 2)],
    }
    with pytest.raises(ToolkitError, match="backward") as exc:
        next(frame_commands("recording.mp4", 1, json.dumps(report)))
    assert exc.value.exit_code == 2


def test_chat_probe_cannot_claim_local_codec_success(invoke, system_ffmpeg, tmp_path):
    reply = invoke("video", "chat", "--probe")
    assert reply.exit_code == 3, reply.output
    status = json.loads(reply.stdout)["result"]
    assert not status["ready"] and "probe" not in status
    assert status["blockers"][0]["code"] == "probe_unavailable"
    assert not (tmp_path / "home/jobs.sqlite3").exists()


def test_git_versions_use_libavformat():
    from cosmos_video.sampling import parse_version

    build = b"ffmpeg version N-118000-g123\nlibavformat    "
    assert parse_version("ffmpeg", build + b"58. 76.100 / 58. 76.100").label.startswith(
        "ffmpeg version N-"
    )
    with pytest.raises(ToolkitError, match="requires 4.4"):
        parse_version("ffmpeg", build + b"58. 45.100 / 58. 45.100")


def test_missing_path_and_vlm_fail_before_sampling(video_chat, tmp_path, monkeypatch):
    invoke, post = video_chat
    monkeypatch.setenv("PATH", str(tmp_path))
    path = tmp_path / "missing.mp4"
    result = invoke("--video", str(path), "--fps", "1")
    assert result.exit_code == 2 and "Expected a local video file" in result.output
    path.touch()
    monkeypatch.delenv("COSMOS_VLM_MODEL")
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT")
    result = invoke("--video", str(path), "--fps", "1")
    assert result.exit_code == 3 and "Invalid settings fields" in result.output
    post.assert_not_awaited()


def test_tool_check_without_vlm_keeps_local_actions_ready(invoke, monkeypatch, tmp_path):
    for name in ("ffmpeg", "ffprobe"):
        binary = tmp_path / name
        binary.write_text(f"#!/bin/sh\necho '{name} version 6.1.1'\n")
        binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT", raising=False)
    monkeypatch.delenv("COSMOS_VLM_MODEL", raising=False)
    result = invoke("video", "--check")
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)["result"]
    assert report["ready"] and report["blockers"] == []
    assert report["capabilities"]["chat"] is False
    assert report["capabilities"]["chat_reason"] == {
        "code": "configuration",
        "message": "Invalid settings fields: endpoint, model",
        "next_action": "Configure the VLM endpoint and model for video chat",
    }


@pytest.mark.parametrize(
    "status,reason", [(None, "unreachable"), (401, "auth"), (200, "configuration")]
)
def test_check_only_disables_chat_when_vlm_fails(
    video_chat, system_ffmpeg, monkeypatch, status, reason
):
    _, post = video_chat
    seen = []

    async def models(client, url, **kwargs):
        seen.append(str(url))
        if status is None:
            raise httpx.ConnectError("offline")
        return httpx.Response(status, json={"data": [{"id": "another-model"}]})

    monkeypatch.setattr(httpx.AsyncClient, "get", models)
    reply = CliRunner().invoke(cli, ["video", "--check"])
    assert reply.exit_code == 0, reply.output
    report = json.loads(reply.stdout)["result"]
    assert report["ready"] and report["blockers"] == []
    assert report["capabilities"]["chat"] is False
    assert report["capabilities"]["chat_reason"]["code"] == reason
    assert len(seen) == 1 and seen[0].endswith("/v1/models")
    reply = CliRunner().invoke(cli, ["video", "--probe"])
    assert reply.exit_code == 0, reply.output
    assert len(seen) == 1
    post.assert_not_awaited()


def test_context_without_probe_flag_stays_offline(monkeypatch):
    from cosmos_video import VLM_TOOL, Video

    version = AsyncMock(return_value=SimpleNamespace(label="6.1.1"))
    monkeypatch.setattr("cosmos_video.version_async", version)
    check = AsyncMock(return_value={"blockers": []})
    monkeypatch.setattr(VLM_TOOL, "check", check)
    ctx = SimpleNamespace(vlm=SimpleNamespace(settings=None))
    report = asyncio.run(Video().check(ctx, None))
    check.assert_not_awaited()
    assert not report["blockers"] and "chat" not in report["capabilities"]


def test_chat_preserves_nested_signed_image_in_private_job_history(
    video_chat, system_ffmpeg, tmp_path
):
    invoke, post = video_chat
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    image = "https://media.test/frame.jpg?sig=private-photo&expires=9"
    content = [
        {"type": "video_url", "video_url": {"url": str(clip)}},
        {"type": "image_url", "image_url": {"url": image}},
    ]
    reply = invoke("--messages", json.dumps([{"role": "user", "content": content}]), "--fps", "4")
    assert reply.exit_code == 0, reply.output
    assert post.await_args.kwargs["json"]["messages"][0]["content"][-1] == content[-1]
    job = json.loads(reply.stdout)["job"]
    assert job["input"]["inputs"]["messages"][0]["content"] == content
    for args in (["jobs", "list"], ["jobs", "get", job["job_id"]]):
        report = CliRunner().invoke(cli, args)
        assert report.exit_code == 0 and image in report.output
    trace = (tmp_path / "home/traces" / (job["job_id"] + ".jsonl")).read_text()
    assert "private-photo" not in trace


@pytest.mark.parametrize(
    "echo", ["private/key=", "private%2Fkey%3D", "private%2fkey%3d", "private%2Fkey%3D."]
)
@pytest.mark.parametrize(
    "target",
    [
        "https://gateway.test/v1?token={}",
        "/v1/chat/completions?token={}",
        "`/v1/chat/completions?token={}`",
        "**/v1/chat/completions?token={}**",
    ],
)
def test_chat_gateway_error_preserves_media_link(
    video_chat, system_ffmpeg, monkeypatch, runtime, echo, target
):
    invoke, post = video_chat
    endpoint = "https://gateway.test/v1?token=private/key="
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", endpoint)
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    image = "https://media.test/still?token=signed-image"
    content = [
        {"type": "image_url", "image_url": {"url": image}},
        {"type": "video_url", "video_url": {"url": str(clip)}},
    ]
    post.return_value = httpx.Response(
        400,
        request=httpx.Request("POST", endpoint),
        json={"error": {"message": f"Rejected POST {target.format(echo)} for {image}"}},
    )
    reply = invoke("--messages", json.dumps([{"role": "user", "content": content}]), "--fps", "1")
    assert reply.exit_code == 6, reply.output
    assert "private/key=" not in reply.output and "private%2fkey%3d" not in reply.output.lower()
    error = json.loads(reply.stdout)["error"]
    assert "Rejected" in error["details"]["message"]
    store = runtime.jobstore
    job = store.list()[0]
    assert job.error["details"] == error["details"]
    saved = store.path.read_bytes().lower()
    assert b"private/key=" not in saved and b"private%2fkey%3d" not in saved
    assert image in error["details"]["message"]
    assert image in json.dumps(job.input)


@pytest.mark.parametrize("change", ["model", "endpoint", "credential"])
def test_chat_retry_binds_vlm_settings(video_chat, system_ffmpeg, monkeypatch, runtime, change):
    from cosmos_toolkit.runtime import Config

    invoke, post = video_chat
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT")
    monkeypatch.delenv("COSMOS_VLM_MODEL")
    settings = {"endpoint": "https://a.test/v1", "model": "model-a", "api_key": {"env": "KEY_A"}}
    monkeypatch.setenv("KEY_A", "secret-a")
    monkeypatch.setenv("KEY_B", "secret-b")
    runtime.save(Config(settings={"vlm": settings}))
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    args = ["--video", str(clip), "--fps", "1", "--prompt", "Describe", "--idempotency-key"]
    first = invoke(*args, "retry")
    assert first.exit_code == 0, first.output
    assert "secret-a" not in first.output
    job = json.loads(first.stdout)["job"]
    again = invoke(*args, "retry")
    assert json.loads(again.stdout)["job"]["job_id"] == job["job_id"]
    updated = {
        "model": {"model": "model-b"},
        "endpoint": {"endpoint": "https://b.test/v1"},
        "credential": {"api_key": {"env": "KEY_B"}},
    }[change]
    runtime.save(Config(settings={"vlm": settings | updated}))
    conflict = invoke(*args, "retry")
    assert conflict.exit_code == 2 and "different input/settings" in conflict.output
    post.assert_awaited_once()
    fresh = invoke(*args, "new")
    assert fresh.exit_code == 0, fresh.output
    assert post.await_count == 2
    assert post.await_args.kwargs["json"]["model"] == updated.get("model", "model-a")
    assert post.await_args.args[0].startswith(updated.get("endpoint", settings["endpoint"]))
    assert job["input"]["settings"]["vlm"]["api_key"]["$cosmos_secret"]["reference"] == {
        "env": "KEY_A"
    }


def test_chat_runner_uses_the_submitted_binding(video_chat, system_ffmpeg, monkeypatch):
    from cosmos_toolkit import execution

    invoke, post = video_chat
    run_job = execution.run_job

    async def change_before_launch(*args, **kwargs):
        monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://other.test/v1")
        monkeypatch.setenv("COSMOS_VLM_MODEL", "other")
        return await run_job(*args, **kwargs)

    monkeypatch.setattr(execution, "run_job", change_before_launch)
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    reply = invoke("--video", str(clip), "--fps", "1", "--prompt", "Describe")
    assert reply.exit_code == 0, reply.output
    assert post.await_args.args[0] == "https://example.test/v1/chat/completions"
    assert post.await_args.kwargs["json"]["model"] == "test"
