# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Action-conditioned video through the configured Generate client."""

from pathlib import Path

from PIL import Image
from pydantic import Field

from cosmos_toolkit import Action, Context, Empty, Tool, ToolkitError
from cosmos_toolkit.generate import (
    GENERATE_TOOL,
    Effective,
    Generated,
    ImageToVideo,
    Settings,
    generate_video,
)
from cosmos_toolkit.outputs import source_file

from .chain import Chunk, can_chain, chain_video
from .trajectory import DOMAINS, Domain, ForwardInput, Trajectory, caption
from .verification import Observed, Verification, verify, video_probe

BACKEND = "openai.video.async"


class Overrides(Empty):
    endpoint: str | None = Field(None, description="Override Generate's /v1 base URL")
    model: str | None = Field(None, description="Served model ID or alias for forward dynamics")
    backend: str | None = Field(None, description="vLLM-Omni via openai.video.async")


def binding(ctx: Context, overrides: Overrides) -> Settings:
    settings = ctx.runtime.settings(
        GENERATE_TOOL, overrides.model_dump(exclude_none=True), "image2video"
    )
    # Configure prefers /videos/sync for ordinary generation. Only the async job
    # reports the action data, so use /videos on that same base for this plugin.
    if overrides.backend not in (None, BACKEND) or settings.backend not in (
        None,
        BACKEND,
        "openai.video.sync",
    ):
        raise ToolkitError("configuration", f"Forward dynamics requires {BACKEND}", 3)
    if not (settings.endpoint.path or "").rstrip("/").endswith(("/v1", "/v1/videos")):
        raise ToolkitError("configuration", "Use a vLLM-Omni /v1 base or /v1/videos URL", 3)
    return settings.model_copy(update={"backend": BACKEND})


class Prediction(Generated, Verification):
    domain: Domain
    submitted_actions: Trajectory
    reported_actions: Trajectory | None
    chunks: list[Chunk] = Field(default_factory=list)


async def predict(ctx: Context, inputs: ForwardInput, settings: Overrides) -> Prediction:
    server = binding(ctx, settings)
    image = await source_file(ctx, inputs.image, "image")
    try:
        with Image.open(image) as frame:
            width, height = frame.size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ToolkitError("invalid_input", "Cannot read the starting image", 2) from exc
    config = DOMAINS[inputs.domain]
    layout = config.layout
    fps = inputs.fps or config.default_fps
    if inputs.output and inputs.output.expanduser().resolve() == image.resolve():
        raise ToolkitError("invalid_input", "Input and output must be different files", 2)
    request = ImageToVideo(
        image=str(image),
        prompt=caption(inputs, width, height, fps),
        size=f"{width}x{height}",
        num_frames=layout.steps + 1,
        fps=fps,
        seed=inputs.seed,
        num_inference_steps=inputs.num_inference_steps,
        guidance_scale=1.0,
        flow_shift=10.0,
        output=inputs.output,
        extra_params={
            "action_mode": "forward_dynamics",
            "domain_name": inputs.domain,
            "action_chunk_size": layout.steps,
            "image_size": config.image_size,
        },
    )

    probe = video_probe(ctx)
    expected = Observed(frames=layout.steps + 1, fps=fps, resolution=request.size)

    async def generate(image: Path, rows: Trajectory, output: Path | None):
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

        part = request.model_copy(
            update={
                "image": str(image),
                "output": output,
                "extra_params": {**request.extra_params, "action": rows},
            }
        )
        video = await generate_video(ctx, part, server, on_completed=completed)
        return video, reported, await verify(ctx, probe, video, expected)

    chunks = []
    if len(inputs.actions) > layout.steps:
        media, chunks, reported = await chain_video(ctx, inputs, image, layout.steps, fps, generate)
        # The aggregate is a local file. Only its constituent videos have backend reports.
        video = Generated(**media.model_dump(), effective=Effective())
        full = expected.model_copy(update={"frames": len(inputs.actions) + 1})
        validation = await verify(ctx, probe, video, full)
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

    async def check(self, ctx, settings):
        capabilities = {
            "domains": list(DOMAINS),
            "layouts": {name: config.describe() for name, config in DOMAINS.items()},
            "backends": [BACKEND],
            "chain": can_chain(),
            "video_validation": video_probe(ctx) is not None,
        }
        try:
            server = binding(ctx, settings)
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
        status["capabilities"] = capabilities
        return status
