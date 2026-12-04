# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations backed by the system FFmpeg installation."""

import asyncio
import json
import math
import os
import subprocess
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from cosmos_toolkit import Empty, ToolkitError

from .sampling import capture, check_version, communicate, local_command, version_async
from .sampling import sample_frames as sample_frames


class VideoInfo(Empty):
    codec: str
    width: int
    height: int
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
        "stream=codec_name,width,height,avg_frame_rate,duration:format=duration",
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


def probe(source: str | Path) -> VideoInfo:
    """Read metadata for the first video stream. Dimensions are the encoded dimensions."""
    args = _probe_args(source)
    check_version("ffprobe")
    with _probe_errors():
        return _metadata(subprocess.check_output(args, stderr=subprocess.DEVNULL))


async def probe_async(source: str | Path) -> VideoInfo:
    args = _probe_args(source)
    await version_async("ffprobe")
    with _probe_errors():
        return _metadata(await capture(*args))


def _metadata(output):
    data = json.loads(output)
    if not data["streams"]:
        raise ToolkitError("invalid_input", "Input has no video stream", 2)
    video = data["streams"][0]
    rate = video.get("avg_frame_rate", "0/0")
    duration = video.get("duration") or data.get("format", {}).get("duration")
    return VideoInfo(
        codec=video["codec_name"],
        width=video["width"],
        height=video["height"],
        fps=float(Fraction(rate)) if rate not in {"0/0", "0", "N/A"} else None,
        duration=float(duration) if duration not in {None, "N/A"} else None,
    )


async def _encode(source: Path, seek: list[str], options: list[str], target: Path) -> None:
    version = await version_async("ffmpeg")
    # FFmpeg 5.1 introduced -fps_mode. Preserve the intervals between decoded frames.
    sync = ["-fps_mode:v", "vfr"] if version >= (5, 1) else ["-vsync", "vfr"]
    inputs = ["-protocol_whitelist", "file", *seek, "-i", str(source)]
    streams = ["-map", "0:V:0", "-map", "0:a:0?"]
    codecs = ["-c:v", "mpeg4", "-q:v", "3", "-enc_time_base:v", "1:60000", "-c:a", "aac"]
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
                "configuration", "FFmpeg needs MPEG-4/AAC encoding and the requested muxer", 3
            )
        if b"no space left" in message or b"disk quota" in message:
            raise ToolkitError("output_write", "Insufficient disk space for video output", 1)
        raise ToolkitError("invalid_input", "FFmpeg could not encode the requested video", 2)


async def clip(source: str | Path, start: float, end: float, output: str | Path) -> Path:
    """Write the half-open time range [start, end) in seconds as an MP4."""
    path = _source(source)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ToolkitError("invalid_input", "Expected finite times with 0 <= start < end", 2)
    dest = Path(output).expanduser().absolute()
    if dest.resolve() == path or dest.is_dir():
        raise ToolkitError("invalid_input", "Choose an output file different from the input", 2)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as staging:
            staged = Path(staging) / "clip.mp4"
            await _encode(
                path, ["-ss", f"{start:.6f}"], ["-t", f"{end - start:.6f}", "-f", "mp4"], staged
            )
            await probe_async(
                staged
            )  # Empty ranges at EOF can produce a successful, video-less MP4.
            staged.chmod(0o600)
            os.replace(staged, dest)
    except OSError as exc:
        raise ToolkitError("output_write", "Could not write the video clip", 1) from exc
    return dest


async def chunk(source: str | Path, seconds: float, output_dir: str | Path) -> list[Path]:
    """Write consecutive, independently decodable MP4s into a new or empty directory."""
    path = _source(source)
    if not math.isfinite(seconds) or seconds < 0.000001:
        raise ToolkitError("invalid_input", "Chunk duration must be at least one microsecond", 2)
    dest = Path(output_dir).expanduser().absolute()
    try:
        if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
            raise ToolkitError("invalid_input", "Choose a new or empty output directory", 2)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as staging:
            parts = Path(staging) / "parts"
            parts.mkdir(mode=0o700)
            await _encode(
                path,
                [],
                [
                    "-force_key_frames",
                    f"expr:gte(t,n_forced*{seconds})",
                    "-f",
                    "segment",
                    "-segment_time",
                    f"{seconds:.6f}",
                    "-reset_timestamps",
                    "1",
                    "-segment_format",
                    "mp4",
                ],
                parts / "chunk-%08d.mp4",
            )
            files = sorted(parts.glob("*.mp4"))
            if not files:
                raise ToolkitError("invalid_input", "No video chunks were produced", 2)
            for file in files:
                file.chmod(0o600)
            parts.rename(dest)
    except OSError as exc:
        raise ToolkitError("output_write", "Could not publish video chunks", 1) from exc
    return [dest / file.name for file in files]
