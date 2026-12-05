# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Transport for the OpenAI-compatible multipart image edits endpoint."""

import base64
from pathlib import Path

import httpx
from pydantic import Field, PositiveInt

from .contracts import Empty, ToolkitError
from .generate_http import check_status


class EditImage(Empty):
    image: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    output: Path | None = None
    size: str | None = None
    seed: int | None = None
    num_inference_steps: PositiveInt | None = None


def image_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ToolkitError("backend_error", "Expected a PNG, JPEG or WebP image", 6)


async def edited_bytes(data):
    yield data


async def edit_response(ctx, client, settings, path, inputs):
    endpoint = str(settings.endpoint)
    fields = inputs.model_dump(exclude={"image", "output"}, exclude_none=True)
    fields.update(model=settings.model, response_format="b64_json", n=1)
    with path.open("rb") as stream:
        ctx.backend_request()
        response = await client.post(endpoint, data=fields, files={"image": stream})
    request_id = response.headers.get("x-request-id")
    if request_id:
        ctx.backend_request(request_id)
    await check_status(response, settings.api_key)
    try:
        body = response.json()
        item = body["data"][0]
        model = body.get("model")
        revised = item.get("revised_prompt")
        if not all(value is None or isinstance(value, str) for value in (model, revised)):
            raise ValueError("Invalid image response metadata")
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
        raise ToolkitError(
            "backend_error",
            "Expected an image-edit response from the configured editing endpoint",
            6,
        ) from exc
    observed = {"expanded_prompt": revised}
    return edited_bytes(data), image_type(data), model, request_id, observed
