# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare a Bridge LeRobot window or a matched video and prepared action array."""

# Example pair https://github.com/NVIDIA/cosmos-framework/blob/301a6246d3fe9399a5caa7671017ef3ee5d3cc94/inputs/omni/action_forward_dynamics_robot.json
# Loader https://github.com/NVIDIA/cosmos-framework/blob/301a6246d3fe9399a5caa7671017ef3ee5d3cc94/cosmos_framework/data/generator/action/datasets/bridge_orig_lerobot_dataset.py#L56-L154

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import forward_inputs

CAMERA = "observation.images.image_0"
DOMAIN = "bridge_orig_lerobot"


def recording_rate(info):
    # The bundled episode has a null robot_type. Its source identifies the dataset.
    source = info.get("source_summary")
    name = source.get("dataset_name") if isinstance(source, dict) else None
    if not name and isinstance(info.get("repo_id"), str):
        name = info["repo_id"].split("/")[-1]
    if name not in ("bridge", DOMAIN):
        raise ValueError("Expected a Bridge recording")
    features = info.get("features")
    if not isinstance(features, dict) or any(
        not isinstance(features.get(key), dict) or features[key].get("shape") != [7]
        for key in ("observation.state", "action")
    ):
        raise ValueError("Expected seven raw Bridge state and action values per row")
    return forward_inputs.recording_rate(info, CAMERA)


def load_dataset(**kwargs):
    from cosmos_framework.data.generator.action.datasets.bridge_orig_lerobot_dataset import (
        BridgeOrigLeRobotDataset,
    )

    return BridgeOrigLeRobotDataset(**kwargs)


def prepare(root, output, start=0, seed=0, num_inference_steps=35, steps=forward_inputs.STEPS):
    forward_inputs.prepare_lerobot(
        root,
        output,
        start,
        seed,
        num_inference_steps,
        loader=load_dataset,
        camera=CAMERA,
        read_rate=recording_rate,
        steps=steps,
    )


def read_actions(path):
    actions = json.loads(path.read_text())
    if not isinstance(actions, list) or len(actions) != forward_inputs.STEPS:
        raise ValueError(f"Expected {forward_inputs.STEPS} prepared Bridge actions")
    for i, row in enumerate(actions):
        if (
            not isinstance(row, list)
            or len(row) != 10
            or not all(type(x) in (int, float) and math.isfinite(x) for x in row)
        ):
            raise ValueError(f"Expected 10 finite numbers in prepared Bridge action {i}")
    return actions


def prepare_pair(video, actions_path, output, prompt, seed=0, num_inference_steps=35):
    forward_inputs.check_inference_steps(num_inference_steps)
    if not prompt or not prompt.strip():
        raise ValueError("Supply the recorded task description with --prompt")
    actions = read_actions(actions_path)
    import av

    # Decode at most one extra frame to reject a clip longer than the supplied window.
    with video.open("rb") as src, av.open(src, format="mp4") as clip:
        if len(clip.streams.video) != 1:
            raise ValueError("Expected one Bridge camera view")
        rate = clip.streams.video[0].average_rate
        if not rate or rate <= 0 or rate.denominator != 1:
            raise ValueError("Expected a positive whole-number video frame rate")
        frames = clip.decode(video=0)
        first = next(frames, None)
        if first is None:
            raise ValueError("Empty Bridge video")
        image = first.to_image()
        times = [first.time, *(frame.time for frame in islice(frames, forward_inputs.STEPS + 1))]
    forward_inputs.check_timestamps(times, int(rate))
    provenance = {
        "video": str(video.resolve()),
        "prepared_actions": str(actions_path.resolve()),
        "normalization": "as supplied",
        "frame_indices": list(range(len(times))),
        "video_timestamps_s": times,
    }
    forward_inputs.write_inputs(
        output,
        image,
        actions,
        provenance,
        domain=DOMAIN,
        view="ego_view",
        fps=int(rate),
        prompt=prompt,
        seed=seed,
        num_inference_steps=num_inference_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Bridge LeRobot directory or a 17-frame MP4")
    parser.add_argument("output", type=Path, help="New directory for the prepared inputs")
    parser.add_argument("--prepared-actions", type=Path, help="Matching normalized Bridge JSON for the MP4")
    parser.add_argument("--prompt", help="Recorded task description for the MP4")
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based row in the LeRobot dataset")
    parser.add_argument(
        "--steps",
        type=int,
        default=forward_inputs.STEPS,
        help="Recorded LeRobot transitions to prepare. More than 16 enables chained inference",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=35)
    args = parser.parse_args()
    try:
        if not args.source.exists():
            parser.error(f"Bridge LeRobot directory or video not found: {args.source}")
        if args.source.is_dir():
            if args.prompt is not None or args.prepared_actions is not None:
                parser.error(
                    "The LeRobot recording supplies the task description and actions. Omit --prompt and --prepared-actions"
                )
            prepare(args.source, args.output, args.start_index, args.seed, args.num_inference_steps, args.steps)
        else:
            if (
                args.prepared_actions is None
                or not args.prompt
                or args.start_index
                or args.steps != forward_inputs.STEPS
            ):
                parser.error("For a video, supply --prepared-actions and --prompt and omit --start-index and --steps")
            prepare_pair(
                args.source, args.prepared_actions, args.output, args.prompt, args.seed, args.num_inference_steps
            )
    except (ValueError, KeyError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
