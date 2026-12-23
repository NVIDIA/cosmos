# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Read frame timestamps and extract matching JPEGs with system FFmpeg."""

import asyncio
import json
import math
import re
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from cosmos_toolkit import ToolkitError


async def communicate(process):
    try:
        return await process.communicate()
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.communicate()
        raise


async def capture(*command):
    process = await asyncio.create_subprocess_exec(
        *command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    data, _ = await communicate(process)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return data


@dataclass(frozen=True)
class ProgramVersion:
    label: str
    supports_fps_mode: bool


def parse_version(program, output):
    text = output.decode(errors="replace")
    line = text.splitlines()[0] if text else "unavailable"
    if release := re.search(r"version n?(\d+\.\d+(?:\.\d+)*)", line):
        version = tuple(map(int, release[1].split(".")))
        if version >= (4, 4):
            return ProgramVersion(release[1], version >= (5, 1))
    elif library := re.search(r"(?m)^libavformat\s+(\d+)\.\s*(\d+)\.\s*(\d+)", text):
        abi = tuple(map(int, library.groups()))
        if abi >= (58, 76):
            return ProgramVersion(line, abi >= (59, 27))
    raise ToolkitError("configuration", f"{program} requires 4.4 or later; found {line}", 3)


async def version_async(program):
    try:
        output = await capture(program, "-version")
    except (OSError, subprocess.CalledProcessError):
        output = b""
    return parse_version(program, output)


def local_command(program, *args):
    return (program, "-v", "error", "-protocol_whitelist", "file", *args)


def probe_command(source, fps):
    if not isinstance(fps, int) or fps <= 0:
        raise ToolkitError("invalid_input", "Sampling FPS must be a positive integer", 2)
    fields = "stream=time_base:frame=best_effort_timestamp:format=start_time"
    return local_command(
        "ffprobe", "-select_streams", "V:0", "-show_entries", fields, "-of", "json", source
    )


def frame_timestamps(frames):
    timestamps = [frame["best_effort_timestamp"] for frame in frames]
    if any(b < a for a, b in pairwise(timestamps)):
        raise ToolkitError("invalid_input", "Video timestamps move backward", 2)
    return timestamps


def frame_commands(source, fps, probe):
    metadata = json.loads(probe)
    frames = metadata["frames"]
    if not frames:
        raise ToolkitError("invalid_input", "Input contains no video frames", 2)
    tick = Fraction(metadata["streams"][0]["time_base"])
    start = Fraction(metadata["format"].get("start_time", "0"))
    timestamps = frame_timestamps(frames)
    origin = timestamps[0] * tick
    last_interval = -1
    for index, pts in enumerate(timestamps):
        seconds = pts * tick - origin
        interval = int(seconds * fps)
        if interval <= last_interval:
            continue
        last_interval = interval
        # Seek near the frame, then select its original PTS, including on VFR input.
        seek_us = max(0, math.floor((pts * tick - start - 1) * 1_000_000))
        command = local_command(
            "ffmpeg",
            "-nostdin",
            "-copyts",
            "-ss",
            f"{seek_us}us",
            "-i",
            source,
            "-map",
            "0:V:0",
            "-vf",
            f"select=eq(pts\\,{pts})",
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-f",
            "image2pipe",
            "pipe:1",
        )
        yield index, float(seconds), command


async def sample_frames_async(source, fps):
    path = str(Path(source).expanduser().resolve())
    probe = probe_command(path, fps)
    for program in ("ffmpeg", "ffprobe"):
        await version_async(program)
    try:
        for index, seconds, command in frame_commands(path, fps, await capture(*probe)):
            jpeg = await capture(*command)
            if not jpeg:
                raise ValueError("Missing frame")
            yield index, seconds, jpeg
    except (
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        IndexError,
        OSError,
        ZeroDivisionError,
    ) as exc:
        raise ToolkitError("invalid_input", "Could not decode video or timestamps", 2) from exc
