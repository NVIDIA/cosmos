# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Transport for the OpenAI-compatible image endpoints: multipart edits and JSON generations."""

import base64
from pathlib import Path

import httpx
from pydantic import Field, PositiveInt

from .contracts import Empty, ToolkitError
from .generate_http import check_status, openai_url
from .nim_generate import pixels

GUIDANCE = "Classifier-free guidance scale"
FLOW_SHIFT = "Flow-matching timestep shift (not a TensorRT-LLM request field)"
SIZE = (
    "WIDTHxHEIGHT, or a Cosmos3 tier: 256, 480 or 720 (16:9), or a tier key such as "
    "256_4_3 (16_9, 1_1, 9_16, 4_3, 3_4); nim takes only the tiers' sizes"
)


class EditImage(Empty):
    image: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    output: Path | None = None
    size: str | None = Field(None, description=SIZE)
    seed: int | None = None
    num_inference_steps: PositiveInt | None = None


class TextToImage(Empty):
    prompt: str = Field(min_length=1)
    output: Path | None = None
    size: str | None = Field(None, description=SIZE)
    seed: int | None = None
    num_inference_steps: PositiveInt | None = None
    guidance_scale: float | None = Field(None, allow_inf_nan=False, description=GUIDANCE)
    flow_shift: float | None = Field(None, allow_inf_nan=False, description=FLOW_SHIFT)
    negative_prompt: str | None = None
    max_sequence_length: PositiveInt | None = Field(
        None,
        description="Prompt token limit; trtllm.images.generations sends 4096 by default "
        "(not on nim)",
    )


# The image-mode body of the TensorRT-LLM recipe
# (skills/cosmos3-inference-generate-media/references/trt-llm.md).
TRTLLM_IMAGE = {
    "format": "png",
    "max_sequence_length": 4096,
    "extra_params": {
        "use_resolution_template": False,
        "use_duration_template": False,
        "use_system_prompt": False,
        "enable_audio": False,
        "output_type": "image",
    },
}


def image_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp":
        message = (
            "Expected an image but the endpoint returned a video;"
            " on TensorRT-LLM use --backend trtllm.images.generations"
        )
        raise ToolkitError("backend_error", message, 6)
    raise ToolkitError("backend_error", "Expected a PNG, JPEG or WebP image", 6)


async def edited_bytes(data):
    yield data


async def edit_response(ctx, client, settings, path, inputs):
    fields = inputs.model_dump(exclude={"image", "output"}, exclude_none=True)
    fields.update(model=settings.model, response_format="b64_json", n=1)
    if inputs.size is not None:
        fields["size"] = pixels(inputs.size)
    with path.open("rb") as stream:
        ctx.backend_request()
        response = await client.post(
            openai_url(settings.endpoint, "/images/edits"), data=fields, files={"image": stream}
        )
    expected = "an image-edit response from the configured editing endpoint"
    return await image_result(ctx, client, settings, response, expected)


async def generation_response(ctx, client, settings, inputs):
    body = inputs.model_dump(exclude={"output"}, exclude_none=True)
    body.update(model=settings.model, response_format="b64_json", n=1)
    if inputs.size is not None:
        body["size"] = pixels(inputs.size)
    if settings.backend == "trtllm.images.generations":
        # TensorRT-LLM runs video mode on this route unless output_type selects its image path.
        body = TRTLLM_IMAGE | body
    ctx.backend_request()
    response = await client.post(openai_url(settings.endpoint, "/images/generations"), json=body)
    expected = "an image response from the configured image generation endpoint"
    return await image_result(ctx, client, settings, response, expected)


async def image_result(ctx, client, settings, response, expected):
    """Read the first image of an OpenAI-compatible images response."""
    endpoint = str(settings.endpoint)
    request_id = response.headers.get("x-request-id")
    if request_id:
        ctx.backend_request(request_id)
    await check_status(response, settings.api_key)
    try:
        body = response.json()
        item = body["data"][0]
        model = body.get("model")
        revised = item.get("revised_prompt")
        model = model if isinstance(model, str) else None
        revised = revised if isinstance(revised, str) else None
        if item.get("b64_json"):
            data = base64.b64decode(item["b64_json"], validate=True)
        else:
            origin = httpx.URL(endpoint)
            location = item["url"]
            if not isinstance(location, str) or not location.strip():
                raise ValueError("Missing image URL")
            url = origin.join(location)
            if (url.scheme, url.host, url.port) != (
                origin.scheme,
                origin.host,
                origin.port,
            ) or url.userinfo:
                raise ValueError("External image URL")
            artifact = await client.get(url, follow_redirects=False)
            await check_status(artifact, settings.api_key)
            data = artifact.content
    except (IndexError, KeyError, ValueError, TypeError, AttributeError, httpx.InvalidURL) as exc:
        raise ToolkitError("backend_error", f"Expected {expected}", 6) from exc
    observed = {"expanded_prompt": revised}
    return edited_bytes(data), image_type(data), model, request_id, observed
