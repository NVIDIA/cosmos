# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare one UMI LeRobot window for cosmos action forward-dynamics."""

# Cookbook example using create_record_from_dataset in ../references/cosmos-framework.md#9-umi-forward-dynamics
# UMI loader https://github.com/NVIDIA/cosmos-framework/blob/de91a58ba61eaf70d8d6ea5889c4b1ca6cc42a84/cosmos_framework/data/generator/action/datasets/umi_lerobot_dataset.py#L45-L177

import argparse
from pathlib import Path

import forward_inputs

CAMERA = "observation.image.right_main_camera_rgb"


def recording_rate(info):
    if info.get("robot_type") != "UMI":
        raise ValueError("Expected a UMI recording with right wrist video")
    return forward_inputs.recording_rate(info, CAMERA)


def load_dataset(**kwargs):
    from cosmos_framework.data.generator.action.datasets.umi_lerobot_dataset import UMILeRobotDataset

    return UMILeRobotDataset(**kwargs)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local UMI LeRobot dataset")
    parser.add_argument("output", type=Path, help="New directory for the prepared inputs")
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based row in the dataset")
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
        prepare(args.root, args.output, args.start_index, args.seed, args.num_inference_steps, args.steps)
    except (ValueError, KeyError, OSError, OverflowError) as exc:
        parser.error(str(exc))
