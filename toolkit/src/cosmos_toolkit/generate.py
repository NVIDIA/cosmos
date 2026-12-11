# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Generate media through a configured Cosmos backend."""

import json
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from pydantic import (
    ConfigDict,
    Field,
    HttpUrl,
    PositiveInt,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from . import endpoint_info, nim_generate
from .async_video import open_video
from .contracts import Action, Context, Empty, Tool, ToolkitError
from .generate_http import check_status, endpoint_headers
from .image_edits import (
    FLOW_SHIFT,
    GUIDANCE,
    SIZE,
    EditImage,
    TextToImage,
    edit_response,
    edited_bytes,
    generation_response,
    image_type,
)
from .outputs import MediaOutput, save_media, source_file

IMAGE_GENERATIONS = ("openai.images.generations", "trtllm.images.generations")
IMAGE_BACKENDS = ("openai.images.edits", *IMAGE_GENERATIONS)


class Settings(Empty):
    endpoint: HttpUrl = Field(
        description="Base URL ending in /v1 (each action adds its route; nim adds /infer), "
        "or a full route URL"
    )
    api_key: SecretStr | None = None
    backend: (
        Literal[
            "openai.video.sync",
            "openai.video.async",
            "openai.images.edits",
            "openai.images.generations",
            "trtllm.images.generations",
            "nim",
        ]
        | None
    ) = Field(
        None,
        description="openai.video.sync, openai.video.async, openai.images.edits, "
        "openai.images.generations, trtllm.images.generations or nim",
    )
    model: str | None = Field(
        None,
        min_length=1,
        validate_default=True,
        description="Required for OpenAI-compatible endpoints",
    )
    model_config = ConfigDict(
        json_schema_extra={
            "if": {"properties": {"backend": {"const": "nim"}}, "required": ["backend"]},
            "else": {"properties": {"model": {"type": "string"}}, "required": ["model"]},
        }
    )
    video_url_mode: Literal["upload", "reference"] = "upload"

    @field_validator("model")
    @classmethod
    def require_openai_model(cls, value, info: ValidationInfo):
        if info.data.get("backend") != "nim" and value is None:
            raise ValueError("OpenAI generation endpoints require a model")
        return value


def served_model(settings: Settings) -> str | None:
    """The model a request names: nim names none, so the NIM's own model is the one served."""
    return None if settings.backend == "nim" else settings.model


class VideoInput(Empty):
    prompt: str = Field(min_length=1)
    output: Path | None = None
    fps: Annotated[int, Field(strict=True, gt=0)] | None = None
    seed: int | None = None
    num_frames: PositiveInt | None = None
    num_inference_steps: PositiveInt | None = None
    guidance_scale: float | None = Field(None, allow_inf_nan=False, description=GUIDANCE)
    flow_shift: float | None = Field(None, allow_inf_nan=False, description=FLOW_SHIFT)
    size: str | None = Field(None, description=SIZE)
    negative_prompt: str | None = None
    extra_params: dict[str, Any] | None = Field(
        None,
        description="Model-specific options as a JSON object, sent as extra_params (not on nim)",
    )

    @field_validator("extra_params")
    @classmethod
    def finite_numbers(cls, value):
        if value is not None:
            json.dumps(value, allow_nan=False)
        return value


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
    sent = set(VideoInput.model_fields) - {"output", "extra_params"}
    fields = inputs.model_dump(include=sent, exclude_none=True)
    fields["model"] = settings.model
    if inputs.size is not None:
        fields["size"] = nim_generate.pixels(inputs.size)
    extra = dict(inputs.extra_params or {})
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
            extra = options | extra
        if extra:
            fields["extra_params"] = json.dumps(extra)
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
    if settings.backend == "nim":
        return await generate_nim(ctx, inputs, settings)
    if settings.backend in IMAGE_BACKENDS:
        raise ToolkitError("invalid_input", "Video actions require a video backend", 2)
    headers = endpoint_headers("video/mp4", settings.api_key)
    try:
        async with httpx.AsyncClient(timeout=None, headers=headers) as client:
            async with video_request(ctx, inputs, settings) as (fields, files):
                await endpoint_info.record(ctx, settings.endpoint, settings.api_key, settings.model)
                async with open_video(ctx, client, settings, fields, files) as video:
                    response, request_id, model, observed = video
                    status = response.status_code
                    await check_status(response, settings.api_key)
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if status != 200 or mime != "video/mp4":
                        raise ToolkitError("backend_error", f"Expected MP4 (HTTP {status})", 6)
                    effective = Effective.model_validate(observed)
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
    endpoint_info.refuse_unsupported(settings.model, "image-edit")
    if inputs.size is not None:  # refuse a bad size before the download and any request
        nim_generate.pixels(inputs.size)
    try:
        path = await source_file(ctx, inputs.image, "image")
        if inputs.output and inputs.output.expanduser().resolve() == path.resolve():
            raise ToolkitError("invalid_input", "Input and output must be different files", 2)
        await endpoint_info.record(ctx, settings.endpoint, settings.api_key, settings.model)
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


def nim_image_payload(inputs: TextToImage) -> dict[str, Any]:
    body = inputs.model_dump(
        include={
            "prompt",
            "seed",
            "num_inference_steps",
            "guidance_scale",
            "flow_shift",
            "negative_prompt",
        },
        exclude_none=True,
    )
    # Same mode and frame count as the Cosmos3 NIM cookbook's t2i.py client.
    body.update(model_mode="text2image", num_frames=1)
    if inputs.size is not None:
        body["resolution"] = nim_generate.video_resolution(inputs.size)
    return body


async def text_to_image(ctx: Context, inputs: TextToImage, settings: Settings) -> Generated:
    if settings.backend not in (None, "nim", *IMAGE_GENERATIONS):
        raise ToolkitError("invalid_input", "Text-to-image requires an image generation backend", 2)
    if settings.backend == "trtllm.images.generations" and inputs.flow_shift is not None:
        # TensorRT-LLM takes the checkpoint's flow schedule and rejects the field with HTTP 422.
        raise ToolkitError("invalid_input", "TensorRT-LLM takes no --flow-shift", 2)
    nim = settings.backend == "nim"
    if nim and inputs.max_sequence_length is not None:
        raise ToolkitError("invalid_input", "The nim backend takes no --max-sequence-length", 2)
    if inputs.size is not None:  # refuse a bad size before any request
        (nim_generate.video_resolution if nim else nim_generate.pixels)(inputs.size)
    try:
        await endpoint_info.record(ctx, settings.endpoint, settings.api_key, served_model(settings))
        headers = endpoint_headers("application/json", settings.api_key)
        async with httpx.AsyncClient(timeout=None, headers=headers) as client:
            if settings.backend == "nim":
                result, model, request_id = await nim_generate.request_result(
                    ctx, client, settings, nim_image_payload(inputs)
                )
                data = nim_generate.image_data(result)
                chunks, mime, observed = edited_bytes(data), image_type(data), {}
            else:
                chunks, mime, model, request_id, observed = await generation_response(
                    ctx, client, settings, inputs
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
        raise ToolkitError("backend_error", "Image generation transport failed", 6) from exc
    return Generated(**media.model_dump(), effective=effective)


async def nim_video_payload(ctx, inputs, settings):
    if inputs.extra_params:
        raise ToolkitError("invalid_input", "The nim backend takes no --extra-params", 2)
    body = inputs.model_dump(
        include={
            "prompt",
            "fps",
            "seed",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "flow_shift",
            "negative_prompt",
        },
        exclude_none=True,
    )
    is_image = isinstance(inputs, ImageToVideo)
    source = inputs.image if is_image else inputs.video
    body["model_mode"] = "video2video" if source else "text2video"
    if is_image:
        body["model_mode"] = "image2video"
    if inputs.size is not None:
        body["resolution"] = nim_generate.video_resolution(inputs.size)
    if isinstance(inputs, Transfer):
        if inputs.size is not None and body["resolution"].split("_")[0] != str(inputs.resolution):
            raise ToolkitError("invalid_input", "Use the same tier for --size and --resolution", 2)
        body.setdefault("resolution", nim_generate.video_resolution(str(inputs.resolution)))
        control = True
        if inputs.control_video:
            control = {
                "video": await nim_generate.media_ref(
                    ctx, inputs.control_video, "video", inputs.output, limit=75_000_000
                )
            }
        body["transfer"] = {inputs.control: control}
    if source:
        body["input_reference"] = await nim_generate.media_ref(
            ctx,
            source,
            "image" if is_image else "video",
            inputs.output,
            reference=not is_image and settings.video_url_mode == "reference",
            limit=15_000_000 if is_image else 75_000_000,
        )
    return body


async def generate_nim(ctx, inputs, settings):
    try:
        body = await nim_video_payload(ctx, inputs, settings)
        await endpoint_info.record(ctx, settings.endpoint, settings.api_key, served_model(settings))
        async with httpx.AsyncClient(timeout=None) as client:
            result, model, request_id = await nim_generate.request_result(
                ctx, client, settings, body
            )
        media = await save_media(
            ctx,
            nim_generate.video_bytes(result),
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
    return Generated(**media.model_dump(), effective=Effective())


class Generate(Tool):
    name = "generate"
    summary = "Generate media using the configured model endpoint"
    Settings = Settings
    default_timeout = 1200
    actions = {
        "image-edit": Action(EditImage, Generated, image_edit, "Edit an image using a prompt"),
        "image2video": Action(ImageToVideo, Generated, generate_video, "Animate a still image"),
        "predict": Action(Predict, Generated, generate_video, "Generate or continue a video"),
        "text2image": Action(
            TextToImage, Generated, text_to_image, "Generate an image from a prompt"
        ),
        "transfer": Action(Transfer, Generated, generate_video, "Apply a video control"),
    }

    async def check(self, ctx: Context, settings: Settings) -> dict[str, Any]:
        info = await endpoint_info.describe(
            settings.endpoint, settings.api_key, served_model(settings)
        )
        backend: dict[str, Any] = {"value": settings.backend, "configured": bool(settings.backend)}
        suggested, endpoint = settings.backend, None
        file = ctx.runtime.config_path
        if info["model_type"] == "generator" and settings.backend != "nim":
            # The configured URL may be another backend's route; nim adds /infer to the /v1 base.
            suggested, endpoint = "nim", info["url"] + "/v1"
            found = " ".join(filter(None, (info["name"], info["version"])))
            backend["advice"] = (
                f"The server looks like a Generator NIM ({found}). Set settings.generate.backend "
                f"to nim and settings.generate.endpoint to {endpoint} in {file}; flags and "
                "COSMOS_GENERATE_<FIELD> override the file"
            )
        elif settings.backend == "nim" and info["model_type"] is None and info["models"]:
            suggested = None
            backend["advice"] = (
                f"The server does not say it is a NIM: {info['url']}/v1/metadata gives no "
                f"model_type. Remove the nim backend (settings.generate.backend in {file}, "
                "COSMOS_GENERATE_BACKEND or --backend), or set an openai.* backend; requests "
                "then name settings.generate.model, one of: " + ", ".join(info["models"])
            )
        capabilities = endpoint_info.capabilities(info["model"])
        source = None
        if capabilities:
            source = "the Cosmos3 workflows in docs/reference/models.md; unlisted actions are tried"
        return endpoint_info.report(
            ctx,
            "generate",
            settings,
            info,
            capabilities,
            source,
            backend,
            suggested,
            nim="generator",
            endpoint=endpoint,
        )


GENERATE_TOOL = Generate()
