# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Read frame timestamps and extract matching JPEGs with system FFmpeg."""

import asyncio
import json
import re
import subprocess
from contextlib import contextmanager, suppress
from fractions import Fraction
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


def parse_version(program, output):
    lines = output.decode(errors="replace").splitlines()
    line = lines[0] if lines else "unavailable"
    match = re.search(r"version n?(\d+\.\d+(?:\.\d+)*)", line)
    version = tuple(map(int, match.group(1).split("."))) if match else ()
    if version < (4, 4):
        raise ToolkitError("configuration", f"{program} requires 4.4 or later; found {line}", 3)
    return version


def check_version(program):
    try:
        output = subprocess.check_output([program, "-version"], stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        output = b""
    return parse_version(program, output)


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
        "ffprobe", "-select_streams", "v:0", "-show_entries", fields, "-of", "json", source
    )


def frame_commands(source, fps, probe):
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
        # Seek near the frame, then select its original PTS, including on VFR input.
        seek = max(0, float(pts * tick - start) - 1)
        command = local_command(
            "ffmpeg",
            "-nostdin",
            "-copyts",
            "-ss",
            str(seek),
            "-i",
            source,
            "-map",
            "0:v:0",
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


@contextmanager
def decode_errors():
    try:
        yield
    except (
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        IndexError,
        OSError,
        ZeroDivisionError,
    ) as exc:
        raise ToolkitError("invalid_input", "Could not decode video or timestamps", 2) from exc


def frame_data(data):
    if not data:
        raise ValueError("Missing frame")
    return data


def sample_frames(source, fps):
    path = str(Path(source).expanduser().resolve())
    probe = probe_command(path, fps)
    for program in ("ffmpeg", "ffprobe"):
        check_version(program)
    with decode_errors():
        metadata = subprocess.check_output(probe, stderr=subprocess.DEVNULL)
        for index, seconds, command in frame_commands(path, fps, metadata):
            yield (
                index,
                seconds,
                frame_data(subprocess.check_output(command, stderr=subprocess.DEVNULL)),
            )


async def sample_frames_async(source, fps):
    path = str(Path(source).expanduser().resolve())
    probe = probe_command(path, fps)
    for program in ("ffmpeg", "ffprobe"):
        await version_async(program)
    with decode_errors():
        for index, seconds, command in frame_commands(path, fps, await capture(*probe)):
            yield index, seconds, frame_data(await capture(*command))
