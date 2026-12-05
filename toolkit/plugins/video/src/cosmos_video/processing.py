# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations backed by the system FFmpeg installation."""

import asyncio
import ctypes
import errno
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import Field

from cosmos_toolkit import Empty, ToolkitError

from .sampling import capture, communicate, local_command, version_async


class VideoInfo(Empty):
    codec: str
    width: int
    height: int
    rotation: int = Field(description="Counterclockwise display rotation in degrees modulo 360")
    fps: float | None
    duration: float | None


def _source(source: str | Path) -> Path:
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ToolkitError("invalid_input", "Expected a local video file", 2)
    return path


def _probe_args(source):
    return local_command(
        "ffprobe",
        "-select_streams",
        "V:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,duration:stream_side_data_list:format=duration",
        "-of",
        "json",
        str(_source(source)),
    )


@contextmanager
def _probe_errors():
    try:
        yield
    except (ValueError, KeyError, ZeroDivisionError, OSError, subprocess.CalledProcessError) as exc:
        raise ToolkitError("invalid_input", "Could not read video metadata", 2) from exc


async def probe_async(source: str | Path) -> VideoInfo:
    args = _probe_args(source)
    await version_async("ffprobe")
    with _probe_errors():
        return _metadata(await capture(*args))


def _metadata(output, *, empty_message="Input has no video stream"):
    data = json.loads(output)
    if not data["streams"]:
        raise ToolkitError("invalid_input", empty_message, 2)
    video = data["streams"][0]
    rate = video.get("avg_frame_rate", "0/0")
    duration = video.get("duration") or data.get("format", {}).get("duration")
    rotation = next(
        (side["rotation"] for side in video.get("side_data_list", []) if "rotation" in side), 0
    )
    return VideoInfo(
        codec=video["codec_name"],
        width=video["width"],
        height=video["height"],
        rotation=round(rotation) % 360,
        fps=float(Fraction(rate)) if rate not in {"0/0", "0", "N/A"} else None,
        duration=float(duration) if duration not in {None, "N/A"} else None,
    )


async def _encode(
    source: Path, start_us: int, options: list[str], target: Path, *, copy_timestamps: bool = False
) -> None:
    version = await version_async("ffmpeg")
    # FFmpeg 5.1 introduced -fps_mode. Preserve the intervals between decoded frames.
    sync = ["-fps_mode:v", "vfr"] if version.supports_fps_mode else ["-vsync", "vfr"]
    inputs = ["-protocol_whitelist", "file", "-ss", f"{start_us}us", "-i", str(source)]
    if copy_timestamps:
        inputs.insert(0, "-copyts")
    streams = ["-map", "0:V:0", "-an"]
    codecs = ["-c:v", "mpeg4", "-q:v", "3", "-enc_time_base:v", "1:60000"]
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        *inputs,
        *streams,
        *sync,
        *codecs,
        *options,
        target.name,
        cwd=target.parent,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _, stderr = await communicate(process)
    if process.returncode:
        message = stderr.lower()
        if any(
            word in message for word in (b"unknown encoder", b"encoder not found", b"output format")
        ):
            raise ToolkitError(
                "configuration", "FFmpeg needs MPEG-4 video encoding and the requested muxer", 3
            )
        if b"no space left" in message or b"disk quota" in message:
            raise ToolkitError("output_write", "Insufficient disk space for video output", 1)
        raise ToolkitError("invalid_input", "FFmpeg could not encode the requested video", 2)


async def _first_video_time(path: Path) -> tuple[int, Fraction, Fraction]:
    """Read the first frame PTS, time base and container start for source-clock trimming."""
    await version_async("ffprobe")
    fields = "stream=time_base:frame=best_effort_timestamp:format=start_time"
    full = ["-select_streams", "V:0", "-show_entries", fields, "-of", "json", str(path)]
    # A short packet read normally reaches the first decoded frame for clip.
    with _probe_errors():
        for interval in (["-read_intervals", "%+#64"], []):
            data = json.loads(await capture(*local_command("ffprobe", *interval, *full)))
            if frames := data.get("frames"):
                scale = Fraction(data["streams"][0]["time_base"])
                start = Fraction(data["format"].get("start_time", "0"))
                return frames[0]["best_effort_timestamp"], scale, start
    raise ToolkitError("invalid_input", "Input has no video frames", 2)


def _microseconds(time: Fraction) -> int:
    return time.numerator * 1_000_000 // time.denominator


def _publish_clip(staged: Path, dest: Path) -> None:
    """Publish the complete MP4 only if the destination is still unused."""
    if os.name == "nt":
        os.rename(staged, dest)  # Windows rename refuses an existing destination.
        return
    try:
        os.link(staged, dest)
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS}:
            raise
        # On a volume without hard links, use the native exclusive rename if available.
        libc = ctypes.CDLL(None, use_errno=True)
        src, dst = os.fsencode(staged), os.fsencode(dest)
        if sys.platform == "linux" and hasattr(libc, "renameat2"):
            result = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
        elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
            result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
        else:
            raise
        if result != 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number), dest) from exc


async def clip(source: str | Path, start: float, end: float, output: str | Path) -> Path:
    """Write the half-open time range [start, end) in seconds as an MP4."""
    path = _source(source)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ToolkitError("invalid_input", "Expected finite times with 0 <= start < end", 2)
    dest = Path(output).expanduser().absolute()
    if dest == path or dest.is_dir():
        raise ToolkitError("invalid_input", "Choose an output file different from the input", 2)
    exists_message = f"Choose a new output file: found {dest.name!r}"
    if os.path.lexists(dest):
        raise ToolkitError("invalid_input", exists_message, 2)
    first_pts, tick, container_start = await _first_video_time(path)
    begin = first_pts * tick + Fraction(str(start))
    stop = first_pts * tick + Fraction(str(end))
    # Select source frames before shifting the output timeline to the requested start.
    options = [
        "-vf",
        f"trim=start_pts={math.ceil(begin / tick)}:end_pts={math.ceil(stop / tick)}",
        "-output_ts_offset",
        f"{-math.ceil(begin * 1_000_000)}us",
        "-f",
        "mp4",
    ]
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as staging:
            staged = Path(staging) / "clip.mp4"
            seek_us = max(0, _microseconds(begin - container_start))
            await _encode(path, seek_us, options, staged, copy_timestamps=True)
            with _probe_errors():
                _metadata(
                    await capture(*_probe_args(staged)),
                    empty_message="No video frames in the requested range",
                )
            try:
                _publish_clip(staged, dest)
            except FileExistsError as exc:
                raise ToolkitError("invalid_input", exists_message, 2) from exc
    except OSError as exc:
        raise ToolkitError("output_write", "Could not write the video clip", 1) from exc
    return dest
