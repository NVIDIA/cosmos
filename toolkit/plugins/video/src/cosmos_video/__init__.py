# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from pydantic import PositiveInt

from cosmos_toolkit import Action, Tool, ToolkitError
from cosmos_toolkit.vlm import ChatInput, ChatOutput, Effective, user_media


def check_version(program):
    try:
        line = subprocess.check_output([program, "-version"], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        line = "unavailable"
    version = re.search(r"version n?(\d+)\.(\d+)", line)
    if not version or tuple(map(int, version.groups())) < (4, 4):
        raise ToolkitError("configuration", f"{program} requires 4.4 or later; found {line}", 3)


def read_local(program, *args):
    return subprocess.check_output(
        [program, "-v", "error", "-protocol_whitelist", "file", *args], stderr=subprocess.DEVNULL
    )


def sample_frames(source, fps):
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


class SampleInput(ChatInput):
    fps: PositiveInt


class SentFrames(Effective):
    sent_frame_indices: list[int]
    sent_timestamps: list[float]


class SampleOutput(ChatOutput):
    effective: SentFrames


async def chat(ctx, inputs, settings):
    history = inputs.history()
    budget = ctx.media.InlineBudget()
    videos = [p for p in user_media(history, budget) if p[2] == "video_url"]
    if len(videos) != 1 or ctx.media.scheme(videos[0][3]):
        raise ToolkitError("invalid_input", "Supply exactly one video and use a local path", 2)
    content, position, _, source = videos[0]
    blocks, indices, timestamps = [], [], []
    for index, seconds, jpeg in sample_frames(source, inputs.fps):
        budget.consume(len(jpeg))
        indices.append(index)
        timestamps.append(seconds)
        blocks.append({"type": "text", "text": f"Frame {index} at {seconds:.6f} s"})
        url = ctx.media.data_url("image/jpeg", jpeg)
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    content[position : position + 1] = blocks
    reply = await ctx.vlm.chat(messages=history, tools=inputs.tools)
    result = reply.model_dump()
    result["effective"].update(sent_frame_indices=indices, sent_timestamps=timestamps)
    return SampleOutput.model_validate({**result, "requested_fps": inputs.fps})


class Video(Tool):
    name = "video"
    summary = "Sample a local video with system FFmpeg and send the frames to the configured VLM"
    actions = {"chat": Action(SampleInput, SampleOutput, chat, summary)}
