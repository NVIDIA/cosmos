# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Action-conditioned video through the configured Generate client."""

import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from PIL import Image
from pydantic import Field

from cosmos_toolkit import Action, Context, Empty, Tool, ToolkitError, endpoint_info
from cosmos_toolkit.async_video import VideoContext
from cosmos_toolkit.generate import (
    GENERATE_TOOL,
    Effective,
    Generated,
    ImageToVideo,
    Settings,
    generate_video,
)
from cosmos_toolkit.outputs import source_file

from .chain import Chunk, chain_video
from .trajectory import DOMAINS, Domain, ForwardInput, Trajectory, caption, layouts
from .verification import Observed, Verification, frame_io, verify, video_capabilities

BACKEND = "openai.video.async"


class Overrides(Empty):
    endpoint: str | None = Field(None, description="Override Generate's /v1 base URL")
    model: str | None = Field(None, description="Served model ID or alias for forward dynamics")
    backend: str | None = Field(None, description="vLLM-Omni via openai.video.async")


def binding_snapshot(runtime, overrides: Overrides) -> dict:
    snapshot = runtime.snapshot_settings(
        GENERATE_TOOL, overrides.model_dump(exclude_none=True), "image2video"
    )
    # Configure prefers /videos/sync for ordinary generation. Only the async job
    # reports the action data, so use /videos on that same base for this plugin.
    if overrides.backend not in (None, BACKEND) or snapshot["backend"] not in (
        None,
        BACKEND,
        "openai.video.sync",
    ):
        raise ToolkitError("configuration", f"Forward dynamics requires {BACKEND}", 3)
    if not httpx.URL(snapshot["endpoint"]).path.rstrip("/").endswith(("/v1", "/v1/videos")):
        raise ToolkitError("configuration", "Use a vLLM-Omni /v1 base or /v1/videos URL", 3)
    if endpoint_info.stored(runtime, snapshot["endpoint"]).get("name") == "trtllm":
        raise ToolkitError(
            "configuration", "TensorRT-LLM video routes do not support flow_shift", 3
        )
    snapshot["backend"] = BACKEND
    return snapshot


class ProbeContext(VideoContext):
    """The explicit setup probe has no execution or persistent observations."""

    def backend_request(self, request_id=None):
        pass

    def observe(self, kind, data, record_id=None):
        return False


class Prediction(Generated, Verification):
    domain: Domain
    submitted_actions: Trajectory
    reported_actions: Trajectory | None
    chunks: list[Chunk] = Field(default_factory=list)


def dimensions(image: Path) -> tuple[int, int]:
    try:
        with Image.open(image) as frame:
            frame.load()
            return frame.size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ToolkitError("invalid_input", "Cannot read the starting image", 2) from exc


async def predict(ctx: Context, inputs: ForwardInput, server: Settings) -> Prediction:
    try:
        image = await source_file(ctx, inputs.image, "image")
    except httpx.TimeoutException as exc:
        raise ToolkitError("timeout", "Starting image download timed out", 9) from exc
    except httpx.ConnectError as exc:
        raise ToolkitError("unreachable", "Could not connect to the image host", 4) from exc
    except httpx.RequestError as exc:
        raise ToolkitError("backend_error", "Starting image download failed", 6) from exc
    config = DOMAINS[inputs.domain]
    layout = config.layout
    fps = inputs.fps or config.default_fps
    if inputs.output and inputs.output.expanduser().resolve() == image.resolve():
        raise ToolkitError("invalid_input", "Input and output must be different files", 2)
    io = frame_io(ctx)
    video_ctx = ctx if isinstance(ctx, VideoContext) else VideoContext(ctx.runtime, ctx.execution)
    original_size = dimensions(image)

    async def generate(source: Path, rows: Trajectory, output: Path | None):
        width, height = original_size if source == image else dimensions(source)
        request = ImageToVideo(
            image=str(source),
            prompt=caption(inputs, width, height, fps),
            size=f"{width}x{height}",
            num_frames=layout.steps + 1,
            fps=fps,
            seed=inputs.seed,
            num_inference_steps=inputs.num_inference_steps,
            guidance_scale=1.0,
            flow_shift=10.0,
            output=output,
            extra_params={
                "action": rows,
                "action_mode": "forward_dynamics",
                "domain_name": inputs.domain,
                "action_chunk_size": layout.steps,
                "image_size": config.image_size,
                **({"action_view_point": inputs.view} if inputs.view == "concat_view" else {}),
            },
        )

        expected = Observed(frames=layout.steps + 1, fps=fps, resolution=request.size)
        reported = None

        def completed(job):
            nonlocal reported
            action = job.get("action")
            if isinstance(action, dict):
                try:
                    reported = layout.validate(action.get("data"))
                except ValueError:
                    # Preserve the completed video if the optional report is malformed.
                    return

        video = await generate_video(replace(video_ctx, on_completed=completed), request, server)
        return video, reported, await verify(io, video, expected)

    chunks = []
    if len(inputs.actions) > layout.steps or inputs.generated_only:
        media, chunks, reported = await chain_video(
            ctx, inputs, image, layout.steps, fps, generate, io
        )
        # The aggregate is a local file. Only its constituent videos have backend reports.
        video = Generated(**media.model_dump(), effective=Effective())
        full = Observed(
            frames=len(inputs.actions) + (0 if inputs.generated_only else 1),
            fps=fps,
            resolution=f"{original_size[0]}x{original_size[1]}",
        )
        validation = await verify(io, video, full)
        for chunk in chunks:
            validation.warnings.extend(
                f"Chunk at step {chunk.start}. {warning}" for warning in chunk.warnings
            )
    else:
        video, reported, validation = await generate(image, inputs.actions, inputs.output)
    return Prediction(
        **video.model_dump(),
        domain=inputs.domain,
        submitted_actions=inputs.actions,
        reported_actions=reported,
        chunks=chunks,
        **validation.model_dump(),
    )


class ActionTool(Tool):
    name = "action"
    summary = "Predict video from a starting image and a prepared action sequence"
    Settings = Overrides
    default_timeout = GENERATE_TOOL.default_timeout
    reports_backend_requests = True
    actions = {
        "forward-dynamics": Action(ForwardInput, Prediction, predict, summary),
    }

    def snapshot_settings(self, runtime, overrides, action):
        snapshot = binding_snapshot(runtime, runtime.settings(self, overrides, action))
        if endpoint_info.capabilities(snapshot["model"]).get("image2video") is False:
            raise ToolkitError("configuration", "This model cannot generate video from an image", 3)
        return snapshot

    def restore_settings(self, runtime, snapshot):
        return runtime.restore_settings(GENERATE_TOOL, snapshot)

    async def check(self, ctx, settings):
        capabilities = {
            "local_layouts": layouts(),
            "server_domains": None,
            "backends": [BACKEND],
            "forward-dynamics": False,
            **await video_capabilities(frame_io(ctx), DOMAINS["umi"].default_fps),
        }
        try:
            server = self.restore_settings(ctx.runtime, binding_snapshot(ctx.runtime, settings))
        except ToolkitError as exc:
            return {
                "capabilities": capabilities,
                "blockers": [
                    {
                        "code": exc.code,
                        "message": str(exc),
                        "next_action": "Configure Generate for forward dynamics on vLLM-Omni",
                    }
                ],
            }
        status = await GENERATE_TOOL.check(ctx, server)
        # /models reports model IDs. Image-to-video alone cannot establish
        # action conditioning or which domains a deployment accepts.
        if status["capabilities"].get("image2video") is False:
            capabilities["server_domains"] = []
        else:
            capabilities["forward-dynamics"] = None
        status["capabilities"] = capabilities
        return status

    async def probe(self, ctx, settings):
        server = self.restore_settings(ctx.runtime, binding_snapshot(ctx.runtime, settings))
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "start.png"
            Image.new("RGB", (256, 256), "gray").save(image)
            layout = DOMAINS["umi"].layout
            # Distinct steps catch a constant or reordered echo, even on a static scene.
            rows = [[0.0] * layout.action_dim for _ in range(layout.steps)]
            rows[0][0], rows[-1][0] = 0.125, -0.125
            inputs = ForwardInput(
                image=str(image),
                domain="umi",
                actions=rows,
                seed=0,
                num_inference_steps=1,
                output=Path(tmp) / "probe.mp4",
            )
            async with asyncio.timeout(self.default_timeout):
                result = await predict(ProbeContext(ctx.runtime), inputs, server)
            if result.reported_actions is None:
                return {
                    "bytes": result.bytes,
                    "reported_actions": False,
                    "warnings": [
                        *result.warnings,
                        "No valid action report. Could not verify the submitted values.",
                    ],
                }
            if result.reported_actions != result.submitted_actions:
                raise ToolkitError(
                    "backend_error", "The server reported different actions for the probe", 6
                )
            return {"bytes": result.bytes, "reported_actions": True, "warnings": result.warnings}
