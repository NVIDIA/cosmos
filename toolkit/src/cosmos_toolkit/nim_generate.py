# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native synchronous /v1/infer for Cosmos3 video and Visual GenAI image editing."""

import base64
import re

from .contracts import ToolkitError
from .generate_http import check_status, endpoint_headers
from .image_edits import image_type
from .outputs import source_file

# Cosmos3 NIM's published resolution keys map to these exact output dimensions.
_SIZES = {
    "256": ("320x192", "256x256", "192x320", "320x256", "256x320"),
    "480": ("832x480", "640x640", "480x832", "736x544", "544x736"),
    "720": ("1280x720", "960x960", "720x1280", "1104x832", "832x1104"),
}
_ASPECTS = ("16_9", "1_1", "9_16", "4_3", "3_4")


def video_resolution(size):
    for tier, dimensions in _SIZES.items():
        if size == tier:
            return tier
        for aspect, pixels in zip(_ASPECTS, dimensions, strict=True):
            key = f"{tier}_{aspect}"
            if size in (pixels, key):
                return key
    raise ToolkitError("invalid_input", f"Unsupported Cosmos3 NIM video resolution: {size}", 2)


async def media_ref(ctx, source, kind, output, *, reference=False, limit=None):
    if reference and ctx.media.scheme(source) == "https":
        return source
    path = await source_file(ctx, source, kind)
    if output and output.expanduser().resolve() == path.resolve():
        raise ToolkitError("invalid_input", "Input and output must be different files", 2)
    path, mime = ctx.media.local_file(str(path), kind)
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1) if limit is not None else stream.read()
    except OSError as exc:
        raise ToolkitError("invalid_input", f"Could not read the input {kind}", 2) from exc
    if limit is not None and len(data) > limit:
        raise ToolkitError("invalid_input", f"Input {kind} exceeds the NIM media limit", 2)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


async def infer(ctx, client, settings, body, *, image=False):
    ctx.backend_request()
    response = await client.post(
        str(settings.endpoint),
        json=body,
        headers=endpoint_headers("application/json", settings.api_key),
    )
    request_id = response.headers.get("x-request-id") or response.headers.get("nvcf-reqid")
    if request_id:
        ctx.backend_request(request_id)
    await check_status(response, settings.api_key)
    try:
        if response.status_code != 200:
            raise ValueError("Expected synchronous completion")
        result = response.json()
        if image:
            artifact = result["artifacts"][0]
            if artifact.get("finishReason", "SUCCESS") != "SUCCESS":
                raise ValueError("Image generation did not succeed")
            encoded = artifact["base64"]
            observed = {"seed": artifact.get("seed")}
        else:
            encoded = result["b64_video"]
            observed = {}
        data = base64.b64decode(encoded, validate=True)
        if not image and (len(data) < 12 or data[4:8] != b"ftyp"):
            raise ValueError("Expected MP4")
        mime = image_type(data) if image else "video/mp4"
        model = result.get("model") or response.headers.get("x-model")
        body_id = result.get("id")
        if not all(v is None or isinstance(v, str) for v in (body_id, model)):
            raise ValueError("Invalid response metadata")
        if observed.get("seed") is not None and type(observed["seed"]) is not int:
            raise ValueError("Invalid reported seed")
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ToolkitError(
            "backend_error", "NIM returned an invalid generation artifact", 6
        ) from exc
    if not request_id and body_id:
        ctx.backend_request(body_id)
    return data, mime, model, request_id or body_id, observed


async def edit_payload(ctx, inputs):
    body = inputs.model_dump(include={"prompt", "seed"}, exclude_none=True)
    if inputs.num_inference_steps is not None:
        body["steps"] = inputs.num_inference_steps
    if inputs.size is not None:
        match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", inputs.size)
        if not match:
            raise ToolkitError("invalid_input", "Expected WIDTHxHEIGHT for NIM image edits", 2)
        body["width"], body["height"] = map(int, match.groups())
        body["resize_response_image"] = False
    body["image"] = await media_ref(ctx, inputs.image, "image", inputs.output)
    return body
