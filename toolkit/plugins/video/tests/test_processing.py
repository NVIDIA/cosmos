# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner
from cosmos_video import processing

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.cli import cli

# Three frames (red, green, blue) at 0, 0.1 and 0.6 seconds, with a 5-second PTS offset.
VIDEO = Path(__file__).with_name("rotated-vfr.mp4")


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("COSMOS_PLUGIN_PATH", raising=False)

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


def test_local_actions_keep_frame_order_and_partial_chunk(invoke, tmp_path):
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
        "video", "clip", "--video", VIDEO, "--start", ".1", "--end", ".6", "--output", dest
    )
    assert result == {"path": str(dest)}
    assert decoded_colors(dest) == "G"
    # Exercise an existing empty path whose parent contains an FFmpeg pattern character.
    folder = tmp_path / "100% video" / "parts"
    folder.mkdir(parents=True)
    result = invoke("video", "chunk", "--video", VIDEO, "--seconds", ".4", "--output-dir", folder)
    files = [folder / "chunk-00000000.mp4", folder / "chunk-00000001.mp4"]
    assert result["paths"] == list(map(str, files))
    assert [decoded_colors(path) for path in files] == ["RG", "B"]
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in [dest, *files])
    assert VIDEO.read_bytes() == original


def test_registered_tool_reads_video_without_model(invoke, tmp_path, monkeypatch):
    package = tmp_path / "plugins" / "readvideo"
    package.mkdir(parents=True)
    (package / "cosmos-plugin.toml").write_text(
        'name="readvideo"\nsummary="Read dimensions"\ndistribution="readvideo"\n'
        '[tools]\nreadvideo="readvideo:Reader"\n'
    )
    (package / "__init__.py").write_text("""from cosmos_toolkit import Tool, Empty
class Source(Empty):
    video: str
class Size(Empty):
    width: int
class Reader(Tool):
    name = "readvideo"
    summary = "Read dimensions"
    Input, Output = Source, Size
    async def execute(self, ctx, inputs, settings):
        return Size(width=ctx.video.probe(inputs.video).width)
""")
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", str(package.parent))
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT", raising=False)
    assert invoke("readvideo", "--video", VIDEO) == {"width": 96}


def test_failures_leave_existing_outputs_intact(tmp_path):
    dest = tmp_path / "clip.mp4"
    dest.write_bytes(b"keep")
    for start, end in [(1, 0), (2, 3)]:
        with pytest.raises(ToolkitError) as error:
            asyncio.run(processing.clip(VIDEO, start, end, dest))
        assert error.value.exit_code == 2
        assert dest.read_bytes() == b"keep"
    with pytest.raises(ToolkitError, match="different from the input"):
        asyncio.run(processing.clip(VIDEO, 0, 1, VIDEO))
    with pytest.raises(ToolkitError, match="new or empty"):
        asyncio.run(processing.chunk(VIDEO, 1, tmp_path))
    with pytest.raises(ToolkitError, match="duration"):
        asyncio.run(processing.chunk(VIDEO, 0, tmp_path / "parts"))
    with pytest.raises(ToolkitError, match="local video"):
        processing.probe("https://example.test/clip.mp4")
    assert list(tmp_path.iterdir()) == [dest]


def test_cancel_chunk_reaps_encoder_and_discards_incomplete_parts(tmp_path, monkeypatch):
    # Stand in for a long encode after FFmpeg has opened the first segment.
    binary = tmp_path / "ffmpeg"
    binary.write_text(
        '#!/bin/sh\nif [ "$1" = "-version" ]; then echo "ffmpeg version 4.4"; exit; fi\n'
        "echo $$ > chunk-00000000.mp4\nexec /bin/sleep 30\n"
    )
    binary.chmod(0o755)

    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    output = tmp_path / "chunks"

    async def cancel_after_first_write():
        task = asyncio.create_task(processing.chunk(VIDEO, 1, output))
        async with asyncio.timeout(5):
            while not list(tmp_path.glob("*/parts/*.mp4")):
                if task.done():
                    await task
                await asyncio.sleep(0.01)
            segment = next(tmp_path.glob("*/parts/*.mp4"))
            pid = int(segment.read_text())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    asyncio.run(cancel_after_first_write())
    assert list(tmp_path.iterdir()) == [binary]


@pytest.mark.parametrize("action", ["probe", "clip", "chunk"])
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
        "chunk": ["--seconds", "1", "--output-dir", str(tmp_path / "parts")],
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
