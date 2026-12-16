# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare one UMI LeRobot window for cosmos action forward-dynamics."""

# Cookbook example using create_record_from_dataset in ../references/cosmos-framework.md#9-umi-forward-dynamics
# UMI loader https://github.com/NVIDIA/cosmos-framework/blob/301a6246d3fe9399a5caa7671017ef3ee5d3cc94/cosmos_framework/data/generator/action/datasets/umi_lerobot_dataset.py#L45-L177

import argparse
import json
import math
from pathlib import Path

CAMERA = "observation.image.right_main_camera_rgb"
STEPS = 16
TOLERANCE_S = 1e-4


def recording_rate(info):
    camera = info.get("features", {}).get(CAMERA, {})
    if info.get("robot_type") != "UMI" or camera.get("dtype") != "video":
        raise ValueError("Expected a UMI recording with right wrist video")
    fps = info.get("fps")
    if type(fps) not in (int, float) or not float(fps).is_integer() or fps <= 0:
        raise ValueError("Expected a positive whole-number recording rate")
    if camera.get("info", {}).get("video.fps", fps) != fps:
        raise ValueError("Video and state rates differ. Align them before preparing actions")
    return int(fps)


def check_window(rows, fps):
    if len(rows) != STEPS + 1:
        raise ValueError(f"Need {STEPS + 1} observations for {STEPS} actions")
    first = rows[0]
    for i, row in enumerate(rows):
        if row["episode_index"] != first["episode_index"] or row["task_index"] != first["task_index"]:
            raise ValueError("The window crosses an episode or task boundary")
        expected = first["timestamp"] + i / fps
        if (
            not math.isfinite(expected)
            or row["frame_index"] != first["frame_index"] + i
            or not math.isclose(row["timestamp"], expected, rel_tol=0, abs_tol=TOLERANCE_S)
        ):
            raise ValueError(f"Expected consecutive observations at {fps} Hz at offset {i}")


def prepare(root, output, start=0, seed=0, num_inference_steps=35):
    if start < 0 or num_inference_steps <= 0:
        raise ValueError("Use a nonnegative start index and positive diffusion step count")
    root, output = root.resolve(), output.absolute()
    info = json.loads((root / "meta/info.json").read_text())
    fps = recording_rate(info)

    from cosmos_framework.data.generator.action.datasets.umi_lerobot_dataset import UMILeRobotDataset
    from cosmos_framework.datasets.generator.action.utils.domain_utils import get_action_dim
    from PIL import Image

    dataset = UMILeRobotDataset(
        root=str(root),
        fps=fps,
        chunk_length=STEPS,
        mode="forward_dynamics",
        viewpoint="wrist_view",
        image_key=CAMERA,
        sample_stride=1,
        action_normalization="quantile",
        tolerance_s=TOLERANCE_S,
    )
    # The loader slices these rows at unit stride. Check boundaries before it decodes video.
    rows = dataset._rows[start : start + STEPS + 1]
    check_window(rows, fps)
    sample = dataset[start]
    actions, video = sample["action"], sample["video"]
    width = get_action_dim(dataset.domain_name)
    if dataset.action_dim != width or actions.shape != (STEPS, width):
        raise ValueError("UMI action shape disagrees with the domain registry")
    if video.shape[:2] != (3, STEPS + 1):
        raise ValueError("Expected one RGB frame per observation")
    # The sample already includes the gripper and the loader's quantile normalization.
    values = json.dumps(actions.tolist(), allow_nan=False)
    image = Image.fromarray(video[:, 0].permute(1, 2, 0).numpy())
    request = {
        "domain": dataset.domain_name,
        "view": dataset.viewpoint,
        "fps": fps,
        "prompt": sample["ai_caption"],
        "seed": seed,
        "num_inference_steps": num_inference_steps,
        "image": str(output / "observation.png"),
        "actions": str(output / "actions.json"),
        "output": str(output / "vision.mp4"),
    }
    episode = dataset._episodes[rows[0]["episode_index"]]
    provenance = {
        "dataset": str(root),
        "source": info.get("source_summary"),
        "episode_index": rows[0]["episode_index"],
        "task_index": rows[0]["task_index"],
        "camera": CAMERA,
        "video": str(dataset._video_path(episode, CAMERA)),
        "video_offset_s": episode.get(f"videos/{CAMERA}/from_timestamp", 0.0),
        "frame_indices": [r["frame_index"] for r in rows],
        "episode_timestamps_s": [r["timestamp"] for r in rows],
        "action_names": dataset.action_names,
        "normalization": dataset.action_normalization,
    }
    output.mkdir(parents=True, exist_ok=False)
    image.save(request["image"])
    (output / "actions.json").write_text(values + "\n")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output / "request.json").write_text(json.dumps(request, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local UMI LeRobot dataset")
    parser.add_argument("output", type=Path, help="New directory for the prepared inputs")
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based row in the dataset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=35)
    args = parser.parse_args()
    try:
        prepare(args.root, args.output, args.start_index, args.seed, args.num_inference_steps)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
