# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Generate media through a configured Cosmos backend."""

import json
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from pydantic import Field, HttpUrl, PositiveInt, SecretStr, model_validator

from .async_video import open_video
from .contracts import Action, Context, Empty, Tool, ToolkitError
from .generate_http import check_status, endpoint_headers
from .image_edits import EditImage, edit_response
from .outputs import MediaOutput, save_media, source_file


class Settings(Empty):
    endpoint: HttpUrl
    api_key: SecretStr | None = None
    model: str = Field(min_length=1)
    backend: Literal["openai.video.sync", "openai.video.async", "openai.images.edits"] | None = None
    video_url_mode: Literal["upload", "reference"] = "upload"


class VideoInput(Empty):
    prompt: str = Field(min_length=1)
    output: Path | None = None
    fps: Annotated[int, Field(strict=True, gt=0)] | None = None
    seed: int | None = None
    num_frames: PositiveInt | None = None
    num_inference_steps: PositiveInt | None = None
    size: str | None = None
    negative_prompt: str | None = None


class ImageToVideo(VideoInput):
    image: str = Field(min_length=1)


class Predict(VideoInput):
    video: str | None = Field(None, min_length=1, description="Optional video to continue")


class Transfer(VideoInput):
    video: str = Field(min_length=1, description="Source video for the transformation")
    control: Literal["edge", "blur", "wsm"] = "edge"
    resolution: Literal[256, 480, 704, 720] = Field(720, description="Transfer resolution tier")
    control_video: str | None = Field(None, min_length=1, description="Precomputed WSM video")

    @model_validator(mode="after")
    def check_control(self):
        if (self.control == "wsm") != (self.control_video is not None):
            raise ValueError("Supply a control video exactly when using wsm control")
        return self


class Effective(Empty):
    sample_args: dict[str, Any] | None = None
    seed: int | None = None
    frames: int | None = None
    fps: float | None = None
    resolution: str | None = None
    expanded_prompt: str | None = None
    not_reported: list[str] = Field(
        default_factory=lambda observed: [name for name, value in observed.items() if value is None]
    )


class Generated(MediaOutput):
    effective: Effective


async def mp4_chunks(response: httpx.Response) -> AsyncIterator[bytes]:
    chunks = response.aiter_bytes(chunk_size=65536)
    first = await anext(chunks, b"")
    if len(first) < 12 or first[4:8] != b"ftyp":
        raise ToolkitError("backend_error", "Generator returned an invalid MP4 header", 6)
    yield first
    async for chunk in chunks:
        yield chunk


@asynccontextmanager
async def video_request(ctx, inputs, settings):
    fields = inputs.model_dump(include=set(VideoInput.model_fields) - {"output"}, exclude_none=True)
    fields["model"] = settings.model
    with ExitStack() as stack:
        refs = {}
        if isinstance(inputs, ImageToVideo):
            refs["input_reference"] = (inputs.image, "image")
        elif inputs.video:
            if settings.video_url_mode == "reference" and ctx.media.scheme(inputs.video) == "https":
                fields["video_reference"] = json.dumps({"video_url": inputs.video})
            else:
                refs["input_reference"] = (inputs.video, "video")
        if isinstance(inputs, Transfer):
            options = {"resolution": str(inputs.resolution)}
            if inputs.control_video:
                refs["control_reference"] = (inputs.control_video, "video")
                fields["control_type"] = inputs.control
            else:
                options[inputs.control] = True
            fields["extra_params"] = json.dumps(options)
        files = {}
        for field, (source, kind) in refs.items():
            path = await source_file(ctx, source, kind)
            if inputs.output and inputs.output.expanduser().resolve() == path.resolve():
                raise ToolkitError("invalid_input", "Input and output must be different files", 2)
            files[field] = stack.enter_context(path.open("rb"))
        if not files:
            # The video API expects multipart even when every part is a form field.
            files = {name: (None, str(value)) for name, value in fields.items()}
            fields = {}
        yield fields, files


async def generate_video(
    ctx: Context, inputs: ImageToVideo | Predict | Transfer, settings: Settings
) -> Generated:
    if settings.backend == "openai.images.edits":
        raise ToolkitError("invalid_input", "Video actions require a video backend", 2)
    headers = endpoint_headers("video/mp4", settings.api_key)
    try:
        async with httpx.AsyncClient(timeout=None, headers=headers) as client:
            async with video_request(ctx, inputs, settings) as (fields, files):
                async with open_video(ctx, client, settings, fields, files) as video:
                    response, request_id, model, observed = video
                    status = response.status_code
                    await check_status(response, settings.api_key)
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if status != 200 or mime != "video/mp4":
                        raise ToolkitError("backend_error", f"Expected MP4 (HTTP {status})", 6)
                    try:
                        effective = Effective.model_validate(observed)
                        if model is not None and not isinstance(model, str):
                            raise ValueError("Invalid model")
                    except ValueError as exc:
                        raise ToolkitError(
                            "backend_error", "Invalid video job metadata", 6
                        ) from exc
                    media = await save_media(
                        ctx,
                        mp4_chunks(response),
                        name="video.mp4",
                        mime="video/mp4",
                        model=model,
                        request_id=request_id,
                        output=inputs.output,
                    )
    except httpx.ConnectError as exc:
        raise ToolkitError("unreachable", "Could not connect to the endpoint", 4) from exc
    except httpx.RequestError as exc:
        raise ToolkitError("backend_error", "Generation transport failed", 6) from exc
    return Generated(**media.model_dump(), effective=effective)


async def image_edit(ctx: Context, inputs: EditImage, settings: Settings) -> Generated:
    if settings.backend not in {None, "openai.images.edits"}:
        raise ToolkitError("invalid_input", "Image editing requires an image edits backend", 2)
    try:
        path = await source_file(ctx, inputs.image, "image")
        if inputs.output and inputs.output.expanduser().resolve() == path.resolve():
            raise ToolkitError("invalid_input", "Input and output must be different files", 2)
        headers = endpoint_headers("application/json", settings.api_key)
        async with httpx.AsyncClient(timeout=None, headers=headers) as client:
            chunks, mime, model, request_id, observed = await edit_response(
                ctx, client, settings, path, inputs
            )
            effective = Effective.model_validate(observed)
            media = await save_media(
                ctx,
                chunks,
                name="image." + mime.split("/")[1],
                mime=mime,
                model=model,
                request_id=request_id,
                output=inputs.output,
            )
    except httpx.ConnectError as exc:
        raise ToolkitError("unreachable", "Could not connect to the endpoint", 4) from exc
    except httpx.RequestError as exc:
        raise ToolkitError("backend_error", "Image edit transport failed", 6) from exc
    return Generated(**media.model_dump(), effective=effective)


class Generate(Tool):
    name = "generate"
    summary = "Generate media using the configured model endpoint"
    Settings = Settings
    default_timeout = 1200
    actions = {
        "image-edit": Action(EditImage, Generated, image_edit, "Edit an image using a prompt"),
        "image2video": Action(ImageToVideo, Generated, generate_video, "Animate a still image"),
        "predict": Action(Predict, Generated, generate_video, "Generate or continue a video"),
        "transfer": Action(Transfer, Generated, generate_video, "Apply a video control"),
    }


GENERATE_TOOL = Generate()
