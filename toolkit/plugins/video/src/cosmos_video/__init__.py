# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from pathlib import Path

from pydantic import Field, PositiveInt

from cosmos_toolkit import Action, Empty, Tool, ToolkitError, __version__
from cosmos_toolkit.vlm import VLM_TOOL, ChatInput, ChatOutput, Effective, user_media

from . import frame_io, processing
from .processing import ChunkOutput, ClipOutput
from .sampling import sample_frames_async, version_async


class SampleInput(ChatInput):
    video: str | None = Field(None, min_length=1, description="Local video path")
    fps: PositiveInt = Field(description="Local sampling rate in frames/s")


class SentFrames(Effective):
    sent_frame_indices: list[int] = Field(description="Zero-based source frame indices")
    sent_timestamps: list[float] = Field(description="Seconds from the first video frame")


class SampleOutput(ChatOutput):
    effective: SentFrames


async def chat(ctx, inputs, settings):
    history = inputs.history()
    budget = ctx.media.InlineBudget()
    videos = [p for p in user_media(history, budget) if p[2] == "video_url"]
    if len(videos) != 1 or ctx.media.scheme(videos[0][3]):
        raise ToolkitError("invalid_input", "Supply exactly one video and use a local path", 2)
    content, position, _, source = videos[0]
    try:
        path = Path(source).expanduser()
        if not path.is_file():
            raise ToolkitError("invalid_input", "Expected a local video file", 2)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolkitError("invalid_input", "Could not read the local video", 2) from exc
    blocks, indices, timestamps = [], [], []
    async for index, seconds, jpeg in sample_frames_async(path, inputs.fps):
        budget.consume(len(jpeg))
        indices.append(index)
        timestamps.append(seconds)
        blocks.append({"type": "text", "text": f"Frame {index} at {seconds:.6f} s"})
        url = ctx.media.data_url("image/jpeg", jpeg)
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    content[position : position + 1] = blocks
    controls = inputs.model_dump(include={"seed", "max_tokens"}, exclude_none=True)
    reply = await ctx.vlm.chat(messages=history, tools=inputs.tools, settings=settings, **controls)
    result = reply.model_dump()
    result["effective"].update(sent_frame_indices=indices, sent_timestamps=timestamps)
    return SampleOutput.model_validate({**result, "requested_fps": inputs.fps})


class Source(Empty):
    video: Path


class ClipInput(Source):
    start: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Inclusive start in seconds from the first video frame",
    )
    end: float = Field(
        gt=0, allow_inf_nan=False, description="Exclusive end in seconds from the first video frame"
    )
    output: Path


class ChunkInput(Source):
    seconds: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Chunk duration in seconds, measured from the first video frame",
    )
    output_dir: Path


async def inspect_video(ctx, inputs, settings):
    return await processing.probe_async(inputs.video)


async def clip_video(ctx, inputs, settings):
    return await processing.clip(inputs.video, inputs.start, inputs.end, inputs.output)


async def chunk_video(ctx, inputs, settings):
    return await processing.chunk(inputs.video, inputs.seconds, inputs.output_dir)


class Video(Tool):
    frame_io = frame_io

    def snapshot_settings(self, runtime, overrides, action):
        snapshot = super().snapshot_settings(runtime, overrides, action)
        if action == "chat":
            snapshot["vlm"] = runtime.snapshot_settings(VLM_TOOL, {})
        return snapshot

    def restore_settings(self, runtime, snapshot):
        if "vlm" in snapshot:
            return runtime.restore_settings(VLM_TOOL, snapshot["vlm"])
        return super().restore_settings(runtime, snapshot)

    async def probe(self, ctx, settings):
        if getattr(ctx, "probe_action", None) == "chat":
            raise ToolkitError(
                "probe_unavailable",
                "Use cosmos video chat --check for the VLM or cosmos video --probe for codecs",
                3,
            )
        # Check a real local round trip without a VLM request or a user job.
        return await frame_io.probe()

    reports_backend_requests = True
    name = "video"
    summary = "Inspect, clip, chunk and sample local video with system FFmpeg"
    actions = {
        "inspect": Action(Source, processing.VideoInfo, inspect_video, "Read local video metadata"),
        "clip": Action(ClipInput, ClipOutput, clip_video, "Save a time range as an MP4"),
        "chunk": Action(
            ChunkInput, ChunkOutput, chunk_video, "Split a video into consecutive MP4 files"
        ),
        "chat": Action(
            SampleInput,
            SampleOutput,
            chat,
            "Sample a local video and send its frames to the configured VLM",
        ),
    }

    async def check(self, ctx, settings):
        versions = {"toolkit": __version__}
        blockers = []
        for program in ("ffmpeg", "ffprobe"):
            try:
                versions[program] = (await version_async(program)).label
            except ToolkitError as exc:
                blockers.append(
                    {
                        "code": exc.code,
                        "message": str(exc),
                        "next_action": f"Install {program} 4.4 or later on PATH",
                    }
                )
        capabilities = {}
        report = {"versions": versions, "capabilities": capabilities, "blockers": blockers}
        if blockers:
            capabilities["chat"] = False
        # Older contexts use this hook for both --check and --probe without
        # distinguishing them. Contact the VLM only for an explicit check.
        elif getattr(ctx, "probing", None) is False:
            try:
                status = await VLM_TOOL.check(ctx, ctx.vlm.settings)
                failures = status["blockers"]
                capabilities["chat"] = not failures
                if failures:
                    capabilities["chat_reason"] = failures[0]
            except ToolkitError as exc:
                capabilities["chat"] = False
                capabilities["chat_reason"] = {
                    "code": exc.code,
                    "message": str(exc),
                    "next_action": "Configure the VLM endpoint and model for video chat",
                }
        return report
