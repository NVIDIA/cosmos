# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Generate media through a configured Cosmos backend."""

import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

import httpx
from pydantic import Field, HttpUrl, PositiveInt, model_validator

from .contracts import Action, Context, Empty, Tool, ToolkitError
from .outputs import MediaOutput, save_media, source_file


class Settings(Empty):
    endpoint: HttpUrl
    model: str = Field(min_length=1)


class ImageToVideo(Empty):
    image: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    output: Path | None = None
    fps: Annotated[int, Field(strict=True, gt=0)] | None = None
    seed: int | None = None
    num_frames: PositiveInt | None = None
    num_inference_steps: PositiveInt | None = None
    size: str | None = None
    negative_prompt: str | None = None


class Effective(Empty):
    sample_args: dict[str, Any] | None = None
    seed: int | None = None
    frames: int | None = None
    fps: float | None = None
    resolution: str | None = None
    expanded_prompt: str | None = None

    not_reported: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def note_missing(self):
        self.not_reported = [
            name for name in type(self).model_fields if getattr(self, name) is None
        ]
        return self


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


async def image2video(ctx: Context, inputs: ImageToVideo, settings: Settings) -> Generated:
    fields = inputs.model_dump(exclude={"image", "output"}, exclude_none=True)
    fields["model"] = settings.model
    headers = {"Accept": "video/mp4"}
    if key := os.getenv("COSMOS_GENERATE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with httpx.AsyncClient(timeout=None, headers=headers) as client:
            path = await source_file(ctx, inputs.image, "image")
            if inputs.output and inputs.output.expanduser().resolve() == path.resolve():
                raise ToolkitError("invalid_input", "Input and output must be different files", 2)
            with path.open("rb") as stream:
                ctx.backend_request()
                files = {"input_reference": stream}
                async with client.stream(
                    "POST", str(settings.endpoint), data=fields, files=files
                ) as response:
                    request_id = response.headers.get("x-request-id")
                    if request_id:
                        ctx.backend_request(request_id)
                    status = response.status_code
                    if status in {413, 429, 503}:
                        raise ToolkitError("capacity", f"Generator returned HTTP {status}", 7)
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if status != 200 or mime != "video/mp4":
                        raise ToolkitError("backend_error", f"Expected MP4 (HTTP {status})", 6)
                    media = await save_media(
                        ctx,
                        mp4_chunks(response),
                        name="video.mp4",
                        mime="video/mp4",
                        model=response.headers.get("x-model"),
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
    actions = {"image2video": Action(ImageToVideo, Generated, image2video, "Animate a still image")}


GENERATE_TOOL = Generate()
