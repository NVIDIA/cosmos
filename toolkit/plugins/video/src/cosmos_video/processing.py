# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations backed by the system FFmpeg installation."""

import asyncio
import json
import math
import os
import re
import subprocess
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from cosmos_toolkit import Empty, ToolkitError


def check_version(program):
    try:
        line = subprocess.check_output([program, "-version"], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        line = "unavailable"
    version = re.search(r"version n?(\d+)\.(\d+)", line)
    number = tuple(map(int, version.groups())) if version else ()
    if number < (4, 4):
        raise ToolkitError("configuration", f"{program} requires 4.4 or later; found {line}", 3)
    return number


def read_local(program, *args):
    return subprocess.check_output(
        [program, "-v", "error", "-protocol_whitelist", "file", *args], stderr=subprocess.DEVNULL
    )


def sample_frames(source, fps):
    if not isinstance(fps, int) or fps <= 0:
        raise ToolkitError("invalid_input", "Sampling FPS must be a positive integer", 2)
    for program in ("ffmpeg", "ffprobe"):
        check_version(program)
    path = str(Path(source).expanduser().resolve())
    fields = "stream=time_base:frame=best_effort_timestamp:format=start_time"
    try:
        probe = read_local(
            "ffprobe", "-select_streams", "v:0", "-show_entries", fields, "-of", "json", path
        )
        metadata = json.loads(probe)
        frames = metadata["frames"]
        if not frames:
            raise ToolkitError("invalid_input", "Input contains no video frames", 2)
        tick = Fraction(metadata["streams"][0]["time_base"])
        start = Fraction(metadata["format"].get("start_time", "0"))
        origin = frames[0]["best_effort_timestamp"] * tick
        last_interval = -1
        for index, frame in enumerate(frames):
            pts = frame["best_effort_timestamp"]
            seconds = pts * tick - origin
            interval = int(seconds * fps)
            if interval <= last_interval:
                continue
            last_interval = interval
            # Seek near the frame, then match its original PTS exactly, including on VFR input.
            seek = max(0, float(pts * tick - start) - 1)
            source_args = ["-nostdin", "-copyts", "-ss", str(seek), "-i", path]
            frame_args = ["-map", "0:v:0", "-vf", f"select=eq(pts\\,{pts})", "-frames:v", "1"]
            jpeg = read_local(
                "ffmpeg", *source_args, *frame_args, "-c:v", "mjpeg", "-f", "image2pipe", "pipe:1"
            )
            if not jpeg:
                raise ValueError("Missing frame")
            yield index, float(seconds), jpeg
    except (subprocess.CalledProcessError, ValueError, KeyError, IndexError, OSError) as exc:
        raise ToolkitError("invalid_input", "Could not decode video or timestamps", 2) from exc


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


def probe(source: str | Path) -> VideoInfo:
    """Read metadata for the first video stream. Dimensions are the encoded dimensions."""
    path = _source(source)
    check_version("ffprobe")
    try:
        data = json.loads(
            read_local(
                "ffprobe",
                "-select_streams",
                "V:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,duration:format=duration",
                "-of",
                "json",
                str(path),
            )
        )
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
    except (ValueError, KeyError, ZeroDivisionError, OSError, subprocess.CalledProcessError) as exc:
        raise ToolkitError("invalid_input", "Could not read video metadata", 2) from exc


async def _encode(source: Path, seek: list[str], options: list[str], target: Path) -> None:
    version = check_version("ffmpeg")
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
    try:
        _, stderr = await process.communicate()
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.communicate()
        raise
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
            probe(staged)  # Empty ranges at EOF can produce a successful, video-less MP4.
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
