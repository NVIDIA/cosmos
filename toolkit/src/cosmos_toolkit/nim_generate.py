# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native synchronous /v1/infer for Cosmos3 video generation."""

import base64
import re

from .contracts import ToolkitError
from .generate_http import check_status, endpoint_headers, openai_url
from .outputs import source_file

# Cosmos3 NIM's published resolution keys map to these exact output dimensions.
# --size takes the same tiers and keys on the OpenAI-compatible backends too.
_SIZES = {
    "256": ("320x192", "256x256", "192x320", "320x256", "256x320"),
    "480": ("832x480", "640x640", "480x832", "736x544", "544x736"),
    "720": ("1280x720", "960x960", "720x1280", "1104x832", "832x1104"),
}
_ASPECTS = ("16_9", "1_1", "9_16", "4_3", "3_4")
# A bare tier means its 16:9 size, as in the generate-media recipe.
_PIXELS = {tier: sizes[0] for tier, sizes in _SIZES.items()} | {
    f"{tier}_{aspect}": pixels
    for tier, sizes in _SIZES.items()
    for aspect, pixels in zip(_ASPECTS, sizes, strict=True)
}


def pixels(size):
    """The WIDTHxHEIGHT an OpenAI-compatible endpoint takes for --size."""
    if re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", size):
        return size
    if size in _PIXELS:
        return _PIXELS[size]
    raise ToolkitError(
        "invalid_input",
        f"Unsupported size: {size}. Use WIDTHxHEIGHT, a tier (256, 480 or 720, 16:9) "
        "or a tier key such as 256_4_3",
        2,
    )


def video_resolution(size):
    for tier, dimensions in _SIZES.items():
        if size == tier:
            return tier
        for aspect, pixels in zip(_ASPECTS, dimensions, strict=True):
            key = f"{tier}_{aspect}"
            if size in (pixels, key):
                return key
    raise ToolkitError("invalid_input", f"Unsupported Cosmos3 NIM resolution: {size}", 2)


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


async def request_result(ctx, client, settings, body):
    ctx.backend_request()
    response = await client.post(
        openai_url(settings.endpoint, "/infer"),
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
        model = result.get("model")
        if model is None:
            model = response.headers.get("x-model")
        body_id = result.get("id")
        if not all(v is None or isinstance(v, str) for v in (body_id, model)):
            raise ValueError("Invalid response metadata")
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ToolkitError(
            "backend_error", "NIM returned an invalid generation artifact", 6
        ) from exc
    if not request_id and body_id:
        ctx.backend_request(body_id)
    return result, model, request_id or body_id


async def video_bytes(result):
    try:
        data = base64.b64decode(result["b64_video"], validate=True)
        if len(data) < 12 or data[4:8] != b"ftyp":
            raise ValueError("Expected MP4")
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolkitError("backend_error", "NIM returned an invalid video artifact", 6) from exc
    yield data


def image_data(result):
    """The JPEG a text2image request returns in `b64_image`."""
    try:
        return base64.b64decode(result["b64_image"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolkitError("backend_error", "NIM returned an invalid image artifact", 6) from exc
