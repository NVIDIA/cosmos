# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import errno
import json
import os
import subprocess
import sys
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


def test_video_leaves_readiness_commands_to_the_framework():
    from cosmos_video import Video

    commands = Video().commands()
    assert "inspect" in commands
    assert {"guide", "check", "probe"}.isdisjoint(commands)


@pytest.mark.usefixtures("system_ffmpeg")
def test_local_actions_keep_frame_order_and_partial_chunk(invoke, tmp_path):
    original = VIDEO.read_bytes()
    info = invoke("video", "inspect", "--video", VIDEO)
    assert info == {
        "width": 96,
        "height": 64,
        "codec": "mpeg4",
        "rotation": 90,
        "duration": pytest.approx(0.85),
        "fps": pytest.approx(60 / 17),
    }
    dest = tmp_path / "one.mp4"
    result = invoke(
        "video", "clip", "--video", VIDEO, "--start", ".09", "--end", ".6", "--output", dest
    )
    assert result == {"path": str(dest), "mime": "video/mp4", "bytes": dest.stat().st_size}
    assert decoded_colors(dest) == "G"
    clipped = invoke("video", "inspect", "--video", dest)
    assert (clipped["width"], clipped["height"], clipped["rotation"]) == (64, 96, 0)
    # Exercise an existing empty path whose parent contains an FFmpeg pattern character.
    folder = tmp_path / "100% video" / "parts"
    folder.mkdir(parents=True)
    folder.chmod(0o750)
    before = folder.stat()
    result = invoke("video", "chunk", "--video", VIDEO, "--seconds", ".2", "--output-dir", folder)
    files = [folder / "chunk-00000000.mp4", folder / "chunk-00000001.mp4"]
    assert result["paths"] == list(map(str, files))
    assert result["start_timestamps"] == [0.0, 0.6]
    assert result["files"] == [
        {"path": str(file), "mime": "video/mp4", "bytes": file.stat().st_size} for file in files
    ]
    assert [decoded_colors(path) for path in files] == ["RG", "B"]
    assert (folder.stat().st_ino, folder.stat().st_mode) == (before.st_ino, before.st_mode)
    sample = folder / "file-created-with-current-umask"
    sample.touch()
    assert all(path.stat().st_mode == sample.stat().st_mode for path in [dest, *files])
    assert VIDEO.read_bytes() == original


# A three-second 30 FPS video starting 0.5 seconds after a silent AAC stream.
AUDIO_LEAD = Path(__file__).with_name("audio-lead-30fps.mp4")


def video_only_frame_count(path):
    report = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,nb_read_frames",
            "-of",
            "json",
            path,
        ]
    )
    (video,) = json.loads(report)["streams"]
    assert (video["codec_type"], video["codec_name"]) == ("video", "mpeg4")
    return int(video["nb_read_frames"])


@pytest.mark.usefixtures("system_ffmpeg")
@pytest.mark.parametrize(
    "seconds,counts", [(2 / 3, [20, 20, 20, 20, 10]), (0.1, [3] * 30), (1, [30] * 3)]
)
def test_chunk_cuts_on_video_frame_clock(invoke, tmp_path, seconds, counts):
    result = invoke(
        "video",
        "chunk",
        "--video",
        AUDIO_LEAD,
        "--seconds",
        seconds,
        "--output-dir",
        tmp_path / "cuts",
    )
    assert [video_only_frame_count(p) for p in result["paths"]] == counts
    assert result["start_timestamps"] == pytest.approx(
        [sum(counts[:i]) / 30 for i in range(len(counts))]
    )


@pytest.mark.usefixtures("system_ffmpeg")
@pytest.mark.parametrize("seconds,counts", [(1, [25, 25]), (0.5, [13, 12, 13, 12])])
def test_timestamp_jump_preserves_all_frames_or_rejects_before_publication(
    tmp_path, monkeypatch, seconds, counts
):
    # 50 MPEG-TS frames at 25 FPS, with an 11-second PTS jump after frame 25.
    source = Path(__file__).with_name("timestamp-jump.ts")
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    folder = tmp_path / "parts"
    folder.mkdir()
    result = CliRunner().invoke(
        cli,
        [
            "video",
            "chunk",
            "--video",
            str(source),
            "--seconds",
            str(seconds),
            "--output-dir",
            str(folder),
        ],
    )
    if result.exit_code == 0:
        paths = json.loads(result.stdout)["result"]["paths"]
        probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames"]
        fields = ["-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"]
        assert [int(subprocess.check_output([*probe, *fields, path])) for path in paths] == counts
    else:
        assert result.exit_code == 2, result.output
        error = json.loads(result.stdout)["error"]
        assert error["code"] == "invalid_input" and "input timestamps" in error["message"]
        assert list(folder.iterdir()) == []


@pytest.mark.parametrize("stop", ["bad_count", "cancel"])
def test_chunk_verification_stops_all_running_probes(processing, tmp_path, monkeypatch, stop):
    files = [tmp_path / f"chunk-{i:08d}.mp4" for i in range(5)]
    for file in files:
        file.touch()
    probe = tmp_path / "ffprobe"
    probe.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "part = Path(sys.argv[-1])\n"
        "marker = part.with_suffix('.pid.tmp')\n"
        "marker.write_text(str(os.getpid()))\n"
        "marker.rename(part.with_suffix('.pid'))\n"
        "while not part.with_suffix('.release').exists(): time.sleep(0.01)\n"
        "print(2)\n"
    )
    probe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2, raising=False)

    async def verify():
        task = asyncio.create_task(processing._verify_chunks(tmp_path, files, list(range(5)), 5))
        try:
            async with asyncio.timeout(5):
                while len(list(tmp_path.glob("*.pid"))) < 2:
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
                if stop == "bad_count":
                    files[0].with_suffix(".release").touch()
                    with pytest.raises(ToolkitError, match="frame count is 2, expected 1") as err:
                        await task
                    assert err.value.code == "invalid_input" and err.value.exit_code == 2
                else:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(verify())
    markers = sorted(tmp_path.glob("*.pid"))
    assert markers == [p.with_suffix(".pid") for p in files[:2]]
    for marker in markers:
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)


def test_unsupported_hard_links_fail_before_encoding(processing, tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", unsupported)
    monkeypatch.setattr(processing, "_encode_chunks", lambda *args: pytest.fail("started encode"))
    folder = tmp_path / "parts"
    with pytest.raises(ToolkitError, match="hard link") as error:
        asyncio.run(processing.chunk(VIDEO, 0.2, folder))
    assert error.value.code == "output_write" and not folder.exists()


def test_nonempty_output_names_hidden_entry(processing, tmp_path):
    leftover = tmp_path / ".cosmos-interrupted"
    leftover.mkdir()
    with pytest.raises(ToolkitError, match=leftover.name) as error:
        asyncio.run(processing.chunk(VIDEO, 0.2, tmp_path))
    assert error.value.exit_code == 2 and list(tmp_path.iterdir()) == [leftover]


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
    assert result["mime"] == "video/mp4" and result["bytes"] == Path(result["path"]).stat().st_size
    assert video_only_frame_count(result["path"]) == count


@pytest.mark.usefixtures("system_ffmpeg")
def test_batched_cuts_match_single_pass(tmp_path, monkeypatch, processing):
    # Unlike the constant-color audio fixture, all 36 source frames are distinct.
    source = Path(__file__).with_name("fractional-start.mp4")
    single = asyncio.run(processing.chunk(source, 0.25, tmp_path / "single"))
    monkeypatch.setattr(processing, "_CUTS_PER_BATCH", 2)
    batched = asyncio.run(processing.chunk(source, 0.25, tmp_path / "batched"))
    assert single.start_timestamps == batched.start_timestamps == [i / 4 for i in range(6)]

    def decode(path):
        return subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                path,
                "-vf",
                "scale=4:4",
                "-pix_fmt",
                "rgb24",
                "-c:v",
                "rawvideo",
                "-f",
                "image2pipe",
                "-",
            ]
        )

    reference = [decode(path) for path in single.paths]
    frames = [part[i : i + 48] for part in reference for i in range(0, len(part), 48)]
    assert len(frames) == len(set(frames)) == 36
    assert [decode(path) for path in batched.paths] == reference


@pytest.mark.usefixtures("system_ffmpeg")
@pytest.mark.parametrize("replacement", [False, True])
def test_failed_publication_preserves_an_existing_directory(
    processing, tmp_path, monkeypatch, replacement
):
    folder = tmp_path / "parts"
    folder.mkdir()
    actual_link = os.link
    first = folder / "chunk-00000000.mp4"
    second = folder / "chunk-00000001.mp4"

    def conflict_on_second_part(source, dest):
        if dest == second:
            if replacement:
                first.unlink()
                first.write_bytes(b"replacement")
            dest.write_bytes(b"another writer")
        actual_link(source, dest)

    # Interpose at the last possible instant, after any ownership check.
    unlink = Path.unlink

    def replace_before_unlink(path, *args, **kwargs):
        if path == first:
            other = tmp_path / "other.mp4"
            other.write_bytes(b"late replacement")
            other.replace(path)
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "link", conflict_on_second_part)
    monkeypatch.setattr(Path, "unlink", replace_before_unlink)
    with pytest.raises(ToolkitError, match="Could not publish") as error:
        asyncio.run(processing.chunk(VIDEO, 0.4, folder))
    assert set(folder.iterdir()) == {first, second}
    assert error.value.details == {"published_paths": [str(first)]}
    if replacement:
        assert first.read_bytes() == b"replacement"
    else:
        assert video_only_frame_count(first) == 2
    assert second.read_bytes() == b"another writer"


def test_invalid_inputs_leave_no_output(tmp_path, processing, system_ffmpeg):
    dest = tmp_path / "unused.mp4"
    for start, end, message in [
        (1, 0, "Expected finite times"),
        (2, 3, "No video frames in the requested range"),
    ]:
        with pytest.raises(ToolkitError, match=message) as error:
            asyncio.run(processing.clip(VIDEO, start, end, dest))
        assert error.value.exit_code == 2
    with pytest.raises(ToolkitError, match="different from the input"):
        asyncio.run(processing.clip(VIDEO, 0, 1, VIDEO))
    marker = tmp_path / "unrelated.mp4"
    marker.write_bytes(b"keep")
    with pytest.raises(ToolkitError, match="new or empty"):
        asyncio.run(processing.chunk(VIDEO, 1, tmp_path))
    with pytest.raises(ToolkitError, match="duration"):
        asyncio.run(processing.chunk(VIDEO, 0, tmp_path / "parts"))
    with pytest.raises(ToolkitError, match="local video"):
        asyncio.run(processing.probe_async("https://example.test/clip.mp4"))
    assert list(tmp_path.iterdir()) == [marker]
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["existing", "dangling", "created_during_encode"])
def test_clip_refuses_existing_output(tmp_path, monkeypatch, processing, system_ffmpeg, kind):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "cosmos"))
    folder = tmp_path / "output"
    folder.mkdir()
    dest = folder / "clip.mp4"
    if kind == "existing":
        dest.write_bytes(b"keep")
    elif kind == "dangling":
        dest.symlink_to("missing")
    else:
        encode = processing._encode

        async def concurrent_writer(*args, **kwargs):
            await encode(*args, **kwargs)
            dest.write_bytes(b"keep")

        monkeypatch.setattr(processing, "_encode", concurrent_writer)
    reply = CliRunner().invoke(
        cli,
        [
            "video",
            "clip",
            "--video",
            str(VIDEO),
            "--start",
            "0",
            "--end",
            ".6",
            "--output",
            str(dest),
        ],
    )
    assert reply.exit_code == 2, reply.output
    error = json.loads(reply.stdout)["error"]
    assert error["code"] == "invalid_input"
    assert error["message"] == "Choose a new output file: found 'clip.mp4'"
    if kind == "dangling":
        assert dest.is_symlink() and os.readlink(dest) == "missing"
    else:
        assert dest.read_bytes() == b"keep"
    assert list(folder.iterdir()) == [dest]


def test_clip_without_hard_links(processing, tmp_path, monkeypatch, system_ffmpeg):
    def unsupported(*args):
        raise OSError(errno.EPERM, "Hard links unavailable")

    monkeypatch.setattr(os, "link", unsupported)
    dest = tmp_path / "clip.mp4"
    with pytest.raises(ToolkitError, match="hard link") as error:
        asyncio.run(processing.clip(VIDEO, 0.09, 0.6, dest))
    assert error.value.code == "output_write" and not list(tmp_path.iterdir())


@pytest.mark.parametrize("link_error", [errno.EOPNOTSUPP, errno.ENOSPC])
def test_clip_keeps_concurrent_output_on_link_error(
    processing, tmp_path, monkeypatch, system_ffmpeg, link_error
):
    dest = tmp_path / "clip.mp4"

    def fail_link(*args):
        dest.write_bytes(b"another writer")
        raise OSError(link_error, os.strerror(link_error))

    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(ToolkitError) as error:
        asyncio.run(processing.clip(VIDEO, 0, 0.6, dest))
    assert error.value.code == "output_write"
    assert dest.read_bytes() == b"another writer"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.usefixtures("system_ffmpeg")
def test_cancel_chunk_reaps_encoder_and_discards_incomplete_parts(
    processing, tmp_path, monkeypatch
):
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
            while not list(output.glob(".cosmos-*/*.mp4")):
                if task.done():
                    await task
                await asyncio.sleep(0.01)
            segment = next(output.glob(".cosmos-*/*.mp4"))
            pid = int(segment.read_text())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    asyncio.run(cancel_after_first_write())
    assert list(tmp_path.iterdir()) == [binary]


@pytest.mark.parametrize("action", ["inspect", "clip", "chunk"])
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
        "inspect": [],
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


def test_frame_io_probe_and_join(system_ffmpeg, invoke, tmp_path):
    from cosmos_video import Video

    assert invoke("video", "--probe")["probe"] == {"frames": 1, "codec": "mpeg4"}
    assert not (tmp_path / "home/jobs.sqlite3").exists()
    io = Video.frame_io
    assert io.API_VERSION == 1

    async def join():
        await io.check_inspection()
        assert (await io.inspect(VIDEO)).frames == 3
        codecs = subprocess.check_output(["ffmpeg", "-hide_banner", "-codecs"], text=True)
        if not any(
            line.strip().startswith("DE") and " png " in line for line in codecs.splitlines()
        ):
            # Some builds ship MPEG-4 without PNG. Local inspection must still work.
            with pytest.raises(ToolkitError, match="PNG and MPEG-4"):
                await io.prepare(tmp_path / "frames", 5)
            return
        seq = await io.prepare(tmp_path / "frames", 5)
        with pytest.raises(ToolkitError, match="Expected 2"):
            await seq.append(VIDEO, expected=2, start=0, stop=2)
        last = await seq.append(VIDEO, expected=3, start=0, stop=2)
        assert last.read_bytes().startswith(b"\x89PNG")
        await seq.append(VIDEO, expected=3, start=1, stop=3)
        for name in ("joined.mkv", "joined"):
            target = tmp_path / name
            await seq.encode(target)
            assert target.read_bytes()[4:8] == b"ftyp"
            info = await io.inspect(target)
            assert (info.frames, info.fps) == (4, 5)
            assert decoded_colors(target) == "RGGB"

    asyncio.run(join())


def test_frame_io_checks_codecs_even_with_valid_version(tmp_path, monkeypatch):
    from cosmos_video import Video

    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text('#!/bin/sh\n[ "$1" = "-version" ] || exit 1\necho "ffmpeg version 6.1"\n')
    ffmpeg.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ToolkitError, match="PNG and MPEG-4"):
        asyncio.run(Video.frame_io.check_chain(5))
    with pytest.raises(ToolkitError, match="ffprobe"):
        asyncio.run(Video.frame_io.check_inspection())


def test_inspect_never_uses_longer_audio_duration(processing):
    video = {"codec_name": "mpeg4", "width": 96, "height": 64}
    report = {"streams": [video], "format": {"duration": "10.0"}}
    assert processing._metadata(json.dumps(report)).duration is None
    video["duration"] = "3.0"
    assert processing._metadata(json.dumps(report)).duration == 3


def test_missing_home_is_an_input_error():
    result = CliRunner().invoke(
        cli, ["video", "inspect", "--video", "~cosmos-user-does-not-exist/clip.mp4"]
    )
    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["code"] == "invalid_input"


def test_clip_never_replaces_last_moment_writer(processing, tmp_path, monkeypatch, system_ffmpeg):
    dest = tmp_path / "clip.mp4"
    link = os.link

    def publish(source, target):
        dest.write_bytes(b"first writer")
        link(source, target)

    monkeypatch.setattr(os, "link", publish)
    with pytest.raises(ToolkitError, match="new output file"):
        asyncio.run(processing.clip(VIDEO, 0.09, 0.6, dest))
    assert dest.read_bytes() == b"first writer"


@pytest.mark.parametrize("failure", ["move", "dimensions"])
def test_append_failure_is_retryable(tmp_path, monkeypatch, failure):
    from cosmos_video import frame_io

    folder = tmp_path / "frames"
    folder.mkdir()
    seq = frame_io.FrameSequence(folder, 5, ())

    async def decode(video, dest, limit, sync):
        for i in range(3):
            width = 16 if video == "bad" and failure == "dimensions" and i == 2 else 8
            header = bytes(12) + b"IHDR" + width.to_bytes(4, "big") + (8).to_bytes(4, "big")
            (dest / f"{i}.png").write_bytes(header + bytes([i]))

    monkeypatch.setattr(frame_io, "_decode", decode)
    rename = Path.rename

    def fail_second(path, dest):
        if dest == folder / "1.png":
            raise OSError("second move failed")
        return rename(path, dest)

    with monkeypatch.context() as patch:
        if failure == "move":
            patch.setattr(Path, "rename", fail_second)
        with pytest.raises(OSError if failure == "move" else ToolkitError):
            asyncio.run(seq.append("bad", expected=3, start=0, stop=2))
    assert list(folder.iterdir()) == []
    assert seq._size is None and seq._count == 0
    last = asyncio.run(seq.append("good", expected=3, start=0, stop=3))
    assert last == folder / "2.png"
    assert [p.read_bytes()[-1] for p in sorted(folder.iterdir())] == [0, 1, 2]


def test_frame_encode_cancel_and_retry(tmp_path, monkeypatch):
    from cosmos_video import frame_io

    folder = tmp_path / "frames"
    folder.mkdir()
    seq = frame_io.FrameSequence(folder, 5, ())
    target = tmp_path / "joined.mp4"
    started = asyncio.Event()

    async def encode(folder, fps, path):
        if not started.is_set():
            path.write_bytes(b"partial")
            started.set()
            await asyncio.sleep(60)
        with path.open("xb") as stream:
            stream.write(b"complete")

    monkeypatch.setattr(frame_io, "_encode", encode)

    async def cancel_then_retry():
        task = asyncio.create_task(seq.encode(target))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert list(tmp_path.iterdir()) == [folder]
        await seq.encode(target)
        assert target.read_bytes() == b"complete"
        target.write_bytes(b"another writer")
        with pytest.raises(ToolkitError):
            await seq.encode(target)
        assert target.read_bytes() == b"another writer"

    asyncio.run(cancel_then_retry())


def test_clip_only_needs_first_timestamp_before_a_reset(monkeypatch):
    from unittest.mock import AsyncMock

    from cosmos_video import processing

    metadata = {
        "frames": [{"best_effort_timestamp": t} for t in (0, 1, 2, 0, 1, 2)],
        "streams": [{"time_base": "1/30"}],
        "format": {},
    }
    monkeypatch.setattr(processing, "version_async", AsyncMock())
    monkeypatch.setattr(processing, "capture", AsyncMock(return_value=json.dumps(metadata)))
    pts, _, _ = asyncio.run(processing._timeline(VIDEO, first_only=True))
    assert pts == [0]
    with pytest.raises(ToolkitError, match="backward"):
        asyncio.run(processing._timeline(VIDEO))
