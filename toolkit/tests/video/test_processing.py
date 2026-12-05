# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.cli import cli

# Three frames (red, green, blue) at 0, 0.1 and 0.6 seconds, with a 5-second PTS offset.
VIDEO = Path(__file__).with_name("rotated-vfr.mp4")


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))

    def run(*args):
        result = CliRunner().invoke(cli, list(map(str, args)))
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)["result"]

    return run


def decoded_colors(path):
    """Read actual frames independently of the plugin's sampler."""
    fields = ["-show_entries", "frame=key_frame", "-of", "json"]
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    frames = json.loads(subprocess.check_output([*probe, *fields, path]))["frames"]
    assert frames[0]["key_frame"] == 1
    colors = []
    for index in range(len(frames)):
        select = ["-vf", f"select=eq(n\\,{index}),scale=1:1", "-frames:v", "1"]
        pixels = ["-pix_fmt", "rgb24", "-c:v", "rawvideo", "-f", "image2pipe", "-"]
        rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, *select, *pixels])
        assert len(rgb) == 3
        colors.append("RGB"[rgb.index(max(rgb))])
    return "".join(colors)


def test_probe_and_clip_on_rotated_video(invoke, tmp_path, system_ffmpeg):
    original = VIDEO.read_bytes()
    info = invoke("video", "probe", "--video", VIDEO)
    assert info == {
        "width": 96,
        "height": 64,
        "codec": "mpeg4",
        "duration": pytest.approx(0.85),
        "fps": pytest.approx(60 / 17),
    }
    dest = tmp_path / "one.mp4"
    result = invoke(
        "video", "clip", "--video", VIDEO, "--start", ".09", "--end", ".6", "--output", dest
    )
    assert result == {"path": str(dest)}
    assert decoded_colors(dest) == "G"
    sample = tmp_path / "file-created-with-current-umask"
    sample.touch()
    assert dest.stat().st_mode == sample.stat().st_mode
    assert VIDEO.read_bytes() == original


# A three-second 30 FPS video starting 0.5 seconds after a silent AAC stream.
AUDIO_LEAD = Path(__file__).with_name("audio-lead-30fps.mp4")


def video_frames_with_audio(path):
    report = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,nb_read_frames",
            "-of",
            "json",
            path,
        ]
    )
    video, audio = json.loads(report)["streams"]
    assert video["codec_name"] == "mpeg4"
    assert audio["codec_name"] == "aac" and int(audio["nb_read_frames"]) > 0
    return int(video["nb_read_frames"])


@pytest.mark.parametrize(
    ("start", "end", "count"),
    [
        ("0", "0.2", 6),
        ("0.11", "0.2", 2),
        ("1.51", "1.6", 2),
        ("0", "0.100001", 4),
    ],
)
def test_clip_uses_first_video_frame_and_accepts_literal_paths(
    invoke, tmp_path, monkeypatch, system_ffmpeg, start, end, count
):
    monkeypatch.chdir(tmp_path)
    Path("null").write_bytes(AUDIO_LEAD.read_bytes())
    result = invoke(
        "video", "clip", "--video", "null", "--start", start, "--end", end, "--output", "1"
    )
    assert result["path"] == str(tmp_path / "1")
    assert video_frames_with_audio(result["path"]) == count


def test_failures_leave_existing_outputs_intact(tmp_path, processing, system_ffmpeg):
    dest = tmp_path / "clip.mp4"
    dest.write_bytes(b"keep")
    for start, end, message in [
        (1, 0, "Expected finite times"),
        (2, 3, "No video frames in the requested range"),
    ]:
        with pytest.raises(ToolkitError, match=message) as error:
            asyncio.run(processing.clip(VIDEO, start, end, dest))
        assert error.value.exit_code == 2
        assert dest.read_bytes() == b"keep"
    with pytest.raises(ToolkitError, match="different from the input"):
        asyncio.run(processing.clip(VIDEO, 0, 1, VIDEO))
    with pytest.raises(ToolkitError, match="local video"):
        asyncio.run(processing.probe_async("https://example.test/clip.mp4"))
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("action", ["probe", "clip"])
def test_local_video_timeout_has_no_remote_outcome(action, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from cosmos_toolkit.cli import cli

    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path))
    pidfile = tmp_path / "pid"
    for name in ["ffmpeg", "ffprobe"]:
        exe = tmp_path / name
        exe.write_text(
            "#!/bin/sh\n"
            + f'if [ "$1" = "-version" ]; then echo "{name} version 4.4"; exit 0; fi\n'
            + f'echo $$ > "{pidfile}"\nexec /bin/sleep 60\n'
        )
        exe.chmod(0o755)
    flags = {
        "probe": [],
        "clip": ["--start", "0", "--end", "1", "--output", str(tmp_path / "out.mp4")],
    }
    result = CliRunner().invoke(
        cli, ["video", action, "--video", str(VIDEO), *flags[action], "--timeout", "0.5"]
    )
    assert result.exit_code == 9, result.output
    job = json.loads(result.stdout)["job"]
    assert job["status"] == "failed" and not any(
        o["record_type"] == "dispatch" for o in job["observations"]
    )
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)
