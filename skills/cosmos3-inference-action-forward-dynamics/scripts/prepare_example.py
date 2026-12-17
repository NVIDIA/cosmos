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


def prepare(domain, image, actions, output, prompt, seed=0, num_inference_steps=35):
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
    if domain != "camera_pose":
        raise ValueError("Expected camera_pose")
    steps, fps, view = 60, 30, "ego_view"
    validate_rows(data, steps, 9)
    if observation.width * 3 != observation.height * 4:
        raise ValueError("Use a 4:3 starting image for the camera example")
    observation = observation.resize((640, 480), Image.Resampling.LANCZOS)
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
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["camera_pose"])
    parser.add_argument("image", type=Path, help="Matched first frame")
    parser.add_argument("actions", type=Path, help="Prepared JSON fixture")
    parser.add_argument("output", type=Path, help="New directory for the prepared inputs")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=35)
    args = parser.parse_args()
    try:
        prepare(args.domain, args.image, args.actions, args.output, args.prompt, args.seed, args.num_inference_steps)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
