# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json
import subprocess
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from cosmos_video import sample_frames

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.cli import cli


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
        list(sample_frames("missing.mp4", 4))
    assert error.value.exit_code == 3


def test_invalid_media(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"invalid")
    with pytest.raises(ToolkitError, match="Could not decode") as error:
        list(sample_frames(path, 4))
    assert error.value.exit_code == 2
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", ""))
        audio.writeframes(bytes(800))
    with pytest.raises(ToolkitError, match="no video frames") as error:
        list(sample_frames(path, 4))
    assert error.value.exit_code == 2


@pytest.fixture
def video_chat(monkeypatch, tmp_path):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("COSMOS_PLUGIN_PATH", raising=False)
    monkeypatch.setenv("COSMOS_VLM_MODEL", "test")
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://example.test/chat")
    response = httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    post = AsyncMock(return_value=response)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    def invoke(*args):
        return CliRunner().invoke(cli, ["video", "chat", *args])

    return invoke, post


def test_chat_sends_rotated_frames_then_local_image(video_chat, tmp_path):
    invoke, post = video_chat
    image = tmp_path / "still.png"
    image.write_bytes(b"abc")
    clip = Path(__file__).with_name("rotated-vfr.mp4")
    content = [
        {"type": "video_url", "video_url": {"url": str(clip)}},
        {"type": "image_url", "image_url": {"url": str(image)}},
    ]
    history = [{"role": "user", "content": content}]
    result = invoke("--messages", json.dumps(history), "--fps", "4")
    assert result.exit_code == 0, result.output
    post.assert_awaited_once()
    request = post.await_args.kwargs["json"]
    assert "media_io_kwargs" not in request
    first, jpeg0, second, jpeg2, still = request["messages"][0]["content"]
    assert first == {"type": "text", "text": "Frame 0 at 0.000000 s"}
    assert second == {"type": "text", "text": "Frame 2 at 0.600000 s"}
    probe = ["ffprobe", "-v", "error", "-f", "image2", "-show_entries", "stream=width,height"]
    jpeg = tmp_path / "frame.jpg"
    for frame in (jpeg0, jpeg2):
        mime, payload = frame["image_url"]["url"].split(",", 1)
        assert frame["type"] == "image_url" and mime == "data:image/jpeg;base64"
        jpeg.write_bytes(base64.b64decode(payload, validate=True))
        assert subprocess.check_output([*probe, "-of", "csv=p=0", jpeg]).strip() == b"64,96"
    assert still == {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}
    effective = json.loads(result.stdout)["result"]["effective"]
    assert effective["sent_frame_indices"] == [0, 2] and effective["sent_timestamps"] == [0, 0.6]


@pytest.mark.parametrize(
    "extra,error",
    [
        ([], "Invalid input fields: fps"),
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
    result = invoke("--check")
    report = json.loads(result.stdout)["result"]
    assert (
        report["ready"] and report["versions"]["ffmpeg"] == report["versions"]["ffprobe"] == "5.1.2"
    )
    (tmp_path / "ffprobe").unlink()
    result = invoke("--check")
    assert (
        result.exit_code == 3
        and "ffprobe" in json.loads(result.stdout)["result"]["blockers"][0]["message"]
    )
    post.assert_not_awaited()
    assert not Runtime().jobstore.list()


def test_chat_timeout_stops_ffprobe_before_model_dispatch(video_chat, monkeypatch, tmp_path):
    import os

    invoke, post = video_chat
    monkeypatch.setenv("PATH", str(tmp_path))
    marker = tmp_path / "pid"
    for name in ("ffmpeg", "ffprobe"):
        exe = tmp_path / name
        exe.write_text(
            "#!/bin/sh\n"
            f'if [ "$1" = "-version" ]; then echo "{name} version 4.4"; exit 0; fi\n'
            f'echo $$ > "{marker}"\nexec /bin/sleep 60\n'
        )
        exe.chmod(0o755)
    result = invoke("--video", str(tmp_path / "clip.mp4"), "--fps", "2", "--timeout", "0.5")
    assert result.exit_code == 9, result.output
    job = json.loads(result.stdout)["job"]
    assert job["status"] == "failed"
    assert not any(o["record_type"] == "dispatch" for o in job["observations"])
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    post.assert_not_awaited()
