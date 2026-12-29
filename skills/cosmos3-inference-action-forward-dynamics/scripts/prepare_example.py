# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare matched images and already converted action fixtures for forward dynamics."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import forward_inputs


def validate_rows(rows, steps, width):
    if not isinstance(rows, list) or len(rows) != steps:
        raise ValueError(f"Expected {steps} actions")
    for i, row in enumerate(rows):
        if (
            not isinstance(row, list)
            or len(row) != width
            or not all(type(v) in (float, int) and math.isfinite(v) for v in row)
        ):
            raise ValueError(f"Expected {width} finite values in action row {i}")


def agibot_rows(data):
    """Check chunk boundaries before flattening the model card's normalized actions."""
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected the AgiBotWorld action-chunk object")
    for key, expected in (
        ("domain_name", "agibotworld"),
        ("view_point", "concat_view"),
        ("fps", 10),
        ("image_size", 480),
        ("action_chunk_size", 16),
        ("action_shape_per_chunk", [16, 29]),
    ):
        if data.get(key) != expected:
            raise ValueError(f"Expected {key}={expected} for the AgiBotWorld example")
    chunks = data.get("action_chunks")
    count = data.get("num_chunks")
    if type(count) is not int or not isinstance(chunks, list) or not chunks or count != len(chunks):
        raise ValueError("Expected num_chunks to match the supplied AgiBotWorld chunks")
    if not isinstance(data.get("prompt"), str) or not data["prompt"].strip():
        raise ValueError("Expected the recorded AgiBotWorld prompt")
    for chunk in chunks:
        validate_rows(chunk, 16, 29)
    return [row for chunk in chunks for row in chunk]


def prepare(domain, image, actions, output, prompt=None, seed=0, num_inference_steps=35):
    from PIL import Image

    forward_inputs.check_inference_steps(num_inference_steps)
    data = json.loads(actions.read_text())
    with Image.open(image) as frame:
        observation = frame.convert("RGB")
    provenance = {
        "sources": {
            name: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in (("image", image), ("actions", actions))
        },
        "source_size": observation.size,
    }
    if domain == "camera_pose":
        steps, fps, view = 60, 30, "ego_view"
        validate_rows(data, steps, 9)
        if not prompt:
            raise ValueError("Supply the camera caption with --prompt")
        if observation.width * 3 != observation.height * 4:
            raise ValueError("Use a 4:3 starting image for the camera example")
        observation = observation.resize((640, 480), Image.Resampling.LANCZOS)
    elif domain == "agibotworld":
        rows = agibot_rows(data)
        if observation.size != (640, 720):
            raise ValueError("Use the matched 640x720 head and wrist composite for the AgiBotWorld example")
        steps, fps, view = data["action_chunk_size"], int(data["fps"]), data["view_point"]
        if prompt is not None and prompt != data["prompt"]:
            raise ValueError("Use the AgiBotWorld prompt supplied with the chunks")
        prompt = data["prompt"]
        provenance["chunk_starts"] = list(range(0, len(rows), 16))
        data = rows
    else:
        raise ValueError("Expected camera_pose or agibotworld")
    provenance["prepared_size"] = observation.size
    forward_inputs.write_inputs(
        output,
        observation,
        data,
        provenance,
        domain=domain,
        view=view,
        fps=fps,
        prompt=prompt,
        seed=seed,
        num_inference_steps=num_inference_steps,
        chunk_steps=steps,
        generated_only=domain == "agibotworld",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["camera_pose", "agibotworld"])
    parser.add_argument("image", type=Path, help="Matched first frame")
    parser.add_argument("actions", type=Path, help="Prepared JSON fixture")
    parser.add_argument("output", type=Path, help="New directory for the prepared inputs")
    parser.add_argument("--prompt", help="Required for camera_pose. AgiBotWorld includes the prompt in its JSON.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=35)
    args = parser.parse_args()
    try:
        prepare(args.domain, args.image, args.actions, args.output, args.prompt, args.seed, args.num_inference_steps)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
