#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Build a TensorRT-LLM image request or check and decode its saved response. No network access."""

import argparse
import base64
import json
from pathlib import Path


PROMPT = Path(__file__).resolve().parents[1] / "assets/prompts/text2image/robot_draping.json"
# references/payloads.md §6.1. Edge-FP8 uses the same image sampler as Edge.
SAMPLING = {"edge": ("640x640", 50, 4.0), "edge-fp8": ("640x640", 50, 4.0), "nano": ("1280x720", 35, 6.0)}


def image_body(model, prompt, guardrails):
    if not isinstance(prompt, dict) or not prompt:
        raise ValueError("Expected the structured prompt asset to be a nonempty JSON object")
    size, steps, guidance = SAMPLING[model]
    return {
        # The image API expects a string here, even when its contents are structured JSON.
        "prompt": json.dumps(prompt, ensure_ascii=True, separators=(",", ":"), allow_nan=False),
        "size": size,
        "format": "png",
        "response_format": "b64_json",
        "max_sequence_length": 4096,
        "seed": 0,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "extra_params": {
            "use_resolution_template": False,
            "use_duration_template": False,
            "use_system_prompt": False,
            "use_guardrails": guardrails,
            "enable_audio": False,
            "output_type": "image",
        },
    }


def decode_png(response):
    """Apply the same response checks as post_image in references/trt-llm.md."""
    try:
        image = base64.b64decode(response["data"][0]["b64_json"], validate=True)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("Expected base64 PNG in data[0].b64_json") from exc
    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("TensorRT-LLM returned a non-PNG image payload")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    request = commands.add_parser("request", help="write an API request to stdout")
    request.add_argument("model", choices=SAMPLING)
    request.add_argument("--prompt", type=Path, default=PROMPT, help="structured prompt asset")
    request.add_argument("--no-guardrails", action="store_false", dest="guardrails")
    decode = commands.add_parser("decode", help="validate the image response and save its PNG")
    decode.add_argument("response", type=Path)
    decode.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "request":
            prompt = json.loads(args.prompt.read_text(encoding="utf-8"))
            print(json.dumps(image_body(args.model, prompt, args.guardrails), separators=(",", ":")))
        else:
            image = decode_png(json.loads(args.response.read_text(encoding="utf-8")))
            args.output.write_bytes(image)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
