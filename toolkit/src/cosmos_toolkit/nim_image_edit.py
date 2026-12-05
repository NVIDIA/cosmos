# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""JSON image edits through the Visual GenAI NIM native /v1/infer route."""

import base64
import re

from .contracts import ToolkitError
from .image_edits import image_type
from .nim_generate import inline_file, request_result
from .outputs import media_bytes


async def edit_response(ctx, client, settings, path, inputs):
    body = inputs.model_dump(include={"prompt", "seed"}, exclude_none=True)
    if inputs.num_inference_steps is not None:
        body["steps"] = inputs.num_inference_steps
    if inputs.size is not None:
        match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", inputs.size)
        if not match:
            raise ToolkitError("invalid_input", "Expected WIDTHxHEIGHT for NIM image edits", 2)
        body["width"], body["height"] = map(int, match.groups())
        body["resize_response_image"] = False
    path, mime = ctx.media.local_file(str(path), "image")
    body["image"] = inline_file(path, mime)
    result, model, request_id = await request_result(ctx, client, settings, body)
    try:
        artifact = result["artifacts"][0]
        reason = artifact.get("finishReason", "SUCCESS")
        if not isinstance(reason, str):
            raise ValueError("Invalid finish reason")
        if reason != "SUCCESS":
            key = settings.api_key.get_secret_value() if settings.api_key else ""
            if key:
                reason = reason.replace(key, "[REDACTED]")
            raise ToolkitError(
                "backend_error",
                "NIM did not complete the image edit",
                6,
                details={"finish_reason": reason[:512]},
            )
        seed = artifact.get("seed")
        if seed is not None and type(seed) is not int:
            raise ValueError("Invalid reported seed")
        data = base64.b64decode(artifact["base64"], validate=True)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ToolkitError("backend_error", "NIM returned an invalid image artifact", 6) from exc
    return media_bytes(data), image_type(data), model, request_id, {"seed": seed}
