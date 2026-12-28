# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare a time-aligned LeRobot window using the Framework robot or hand loader."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import forward_inputs


class Recipe(NamedTuple):
    robot_type: str
    fps: int
    cameras: tuple[str, ...]
    fields: dict[str, int]


SIDE_VIEWS = ("observation.images.camera_left", "observation.images.camera_right")
RECIPES = {
    "hand_pose": Recipe(
        "human_demo",
        15,
        ("observation.images.main",),
        {
            "observation.state.camera_position": 3,
            "observation.state.camera_rotation": 4,
            "observation.state.hand_right_cam": 63,
            "observation.state.hand_right_cam_rotation": 84,
            "observation.state.hand_left_cam": 63,
            "observation.state.hand_left_cam_rotation": 84,
        },
    ),
    "robomind-ur": Recipe("ur_1rgb", 10, ("observation.images.camera_top",), {"actions.joint_position": 7}),
    "fractal": Recipe("google_robot", 3, ("observation.images.image",), {"observation.state": 8, "action": 7}),
    "robomind-franka": Recipe(
        "franka_3rgb",
        10,
        ("observation.images.camera_top", *SIDE_VIEWS),
        {"observation.states.end_effector": 6, "actions.joint_position": 8},
    ),
    "robomind-franka-dual": Recipe(
        "franka_fr3_dual",
        10,
        ("observation.images.camera_front", *SIDE_VIEWS),
        {"observation.states.end_effector": 12, "actions.joint_position": 16},
    ),
}


def load_dataset(domain, **kwargs):
    if domain == "hand_pose":
        from cosmos_framework.data.generator.action.datasets.human_hand_pose_lerobot_dataset import (
            HumanHandPoseLeRobotDataset,
        )

        return HumanHandPoseLeRobotDataset(**kwargs)

    if domain == "robomind-ur":
        from cosmos_framework.data.generator.action.datasets.robomind_ur_dataset import RoboMINDURDataset

        return RoboMINDURDataset(**kwargs)

    if domain in ("robomind-franka", "robomind-franka-dual"):
        from cosmos_framework.data.generator.action.datasets.robomind_franka_dataset import RoboMINDFrankaDataset

        return RoboMINDFrankaDataset(embodiment_type=domain, viewpoint="concat_view", **kwargs)

    from cosmos_framework.data.generator.action.datasets.fractal_lerobot_dataset import FractalLeRobotDataset

    class FractalWindow(FractalLeRobotDataset):
        # The pinned loader assigns its filtered rows to a read-only property.
        # Retain its episode exclusions without changing the global base class.
        @FractalLeRobotDataset._rows.setter
        def _rows(self, rows):
            self._rows_cache = rows

    return FractalWindow(**kwargs)


class Alignment(NamedTuple):
    state_stride: int
    video_stride: int
    state_offset: int = 0


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# These corrections were checked against the original episodes. Match the state
# table and all source views before overriding the recording's declared timing.
# The hashes are of the media bytes, not the Git LFS pointer files.
class Example(NamedTuple):
    count: int
    declared_camera_fps: int
    # (byte count, SHA-256) for the state table, then each camera in recipe order.
    files: tuple[tuple[int, str], ...]
    alignment: Alignment


EXAMPLES = {
    # Fractal episode 12202 starts one state ahead of the packaged camera index.
    "fractal": Example(
        37,
        3,
        (
            (6792, "d915eec9c31631c064cee66ed5884b5c73241b03ddff158aa5a38bbcf91f8fc2"),
            (184777, "6e45459dc96a700bbe77e99a749ca15bd90d963eb732d588534549bbcc00b153"),
        ),
        Alignment(1, 1, 1),
    ),
    # The dual-arm pouring example keeps all 30 Hz robot rows but its camera
    # frames already advance at 10 Hz. Compare against the original episode 80.
    "robomind-franka-dual": Example(
        477,
        30,  # All three declarations are 30, although these exact MP4s play at 10 fps.
        (
            (85968, "35ec605a2c09d27338408fb61fc883408346d5a53a714e0d579defb8a9cf6a7c"),
            (24741792, "e8e83d80d6a240d1497db0ae1a44f84a2b5ad1527dfb505bf8e05503c48a3c6a"),
            (9263950, "5a8b2615517cd6ff05b9d0ec2f28dcb2158c6c32eb34ecf484ef2905bcc5cc95"),
            (6953206, "12d9cf62c08057c9cd2c7d4e2b40cc4d8f3176d50374c06020dc3f0c042d6f1c"),
        ),
        Alignment(3, 1),
    ),
}


def example_files(root, recipe):
    states = root / "data/chunk-000/file-000.parquet"
    videos = [root / "videos" / key / "chunk-000/file-000.mp4" for key in recipe.cameras]
    return states, videos


def matches_example(root, recipe, example):
    # Use file sizes to skip unrelated recordings without trusting meta/info.json
    # or hashing potentially large videos from other datasets.
    states, videos = example_files(root, recipe)
    matches = [
        path.is_file() and path.stat().st_size == size and digest(path) == expected
        for path, (size, expected) in zip([states, *videos], example.files, strict=True)
    ]
    if any(matches) and not all(matches):
        raise ValueError("Check the example's original states and video files. Fetch media with Git LFS")
    return all(matches)


def check_example_episode(dataset, recipe, example):
    """Bind the special timing correction to the files the loader actually reads."""
    states, videos = example_files(dataset._root, recipe)
    # Framework concatenates every matching parquet file before indexing a window.
    if list((dataset._root / "data").glob("chunk-*/file-*.parquet")) != [states]:
        raise ValueError("Expected a single matching state file for this episode")
    if set(dataset._episodes) != {0} or len(dataset._rows) != example.count:
        raise ValueError("Expected the original example episode and state count")
    episode = dataset._episodes[0]
    offsets = {
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": example.count,
    }
    if any(episode.get(key, expected) != expected for key, expected in offsets.items()):
        raise ValueError("Unexpected state file or offsets in the example episode")
    duration = example.count / recipe.fps
    for camera, video in zip(recipe.cameras, videos, strict=True):
        start = episode.get(f"videos/{camera}/from_timestamp", 0.0)
        end = episode.get(f"videos/{camera}/to_timestamp", duration)
        if (
            dataset._video_path(episode, camera) != video
            or start != 0
            or type(end) not in (int, float)
            or not math.isclose(end, duration, abs_tol=forward_inputs.TOLERANCE_S)
        ):
            raise ValueError(f"Unexpected video file or offsets for {camera} in the example episode")


def alignment_for(root, domain, info):
    recipe = RECIPES[domain]
    if not isinstance(info, dict) or info.get("robot_type") != recipe.robot_type:
        raise ValueError(f"Expected a {recipe.robot_type} recording for {domain}")
    example = EXAMPLES.get(domain)
    if example and matches_example(root, recipe, example):
        for field, expected in (("total_frames", example.count), ("total_episodes", 1), ("fps", recipe.fps)):
            if info.get(field) != expected:
                raise ValueError(f"Expected {field}={expected} in meta/info.json for the bundled {domain} example")
        for camera in recipe.cameras:
            forward_inputs.recording_rate(info, camera, expected_camera_fps=example.declared_camera_fps)
        return example.alignment

    rates = {forward_inputs.recording_rate(info, camera) for camera in recipe.cameras}
    source_fps = rates.pop()  # Every camera was checked against the same recording rate.
    if source_fps % recipe.fps:
        raise ValueError(f"Cannot sample {source_fps} Hz at {recipe.fps} Hz without interpolation")
    stride = source_fps // recipe.fps
    return Alignment(stride, stride)


def aligned_window(rows, start, steps, fps, alignment, *, float32=False):
    """Select observations first. Subsampling the resulting pose deltas loses motion."""
    state_stride, video_stride, offset = alignment
    # For matched cameras start is already a raw row. A verified example
    # may have more state rows per video frame or a shifted first camera frame.
    first = start * state_stride // video_stride + offset
    last = first + steps * state_stride
    source = rows[start : last + 1]
    forward_inputs.check_window(source, fps, last - start, float32=float32)
    states = source[first - start :: state_stride]
    frames = source[: steps * video_stride + 1 : video_stride]
    # The loaders decode each camera by timestamp but derive poses from state fields.
    aligned = [dict(state, timestamp=frame["timestamp"]) for state, frame in zip(states, frames, strict=True)]
    return aligned, {
        "state_frame_indices": [r["frame_index"] for r in states],
        "video_frame_indices": [r["frame_index"] for r in frames],
        "state_stride": state_stride,
        "video_stride": video_stride,
        "state_offset": offset,
    }


def check_robot_rows(rows, recipe):
    # The pose converters slice columns. Check the full width before any extra
    # arm, missing gripper or non-finite component can silently disappear.
    for row in rows:
        for field, width in recipe.fields.items():
            values = row.get(field)
            if (
                not isinstance(values, list)
                or len(values) != width
                or not all(type(value) in (float, int) and math.isfinite(value) for value in values)
            ):
                raise ValueError(f"Expected {width} finite values in {field} at frame {row['frame_index']}")


def prepare(domain, root, output, start=0, steps=forward_inputs.STEPS, seed=0, num_inference_steps=35):
    forward_inputs.check_inference_steps(num_inference_steps)
    if start < 0 or steps < forward_inputs.STEPS:
        raise ValueError("Use a nonnegative start index and at least 16 actions")
    root = root.resolve()
    info = json.loads((root / "meta/info.json").read_text())
    recipe = RECIPES[domain]
    alignment = alignment_for(root, domain, info)
    dataset = load_dataset(
        domain,
        root=str(root),
        fps=recipe.fps,
        chunk_length=steps,
        mode="forward_dynamics",
        sample_stride=1,
        action_normalization="quantile",
        tolerance_s=forward_inputs.TOLERANCE_S,
    )
    example = EXAMPLES.get(domain)
    if example and alignment == example.alignment:
        check_example_episode(dataset, recipe, example)
    rows, timing = aligned_window(
        dataset._rows,
        start,
        steps,
        info["fps"],
        alignment,
        float32=info["features"].get("timestamp", {}).get("dtype") == "float32",
    )
    check_robot_rows(rows, recipe)
    if domain == "hand_pose":
        # This loader already strides through the original rows. Its sample
        # indices exclude incomplete starts at the end of every episode.
        first = rows[0].get("subtask_index")
        stop = start + steps * alignment.state_stride + 1
        if any(row.get("subtask_index") != first for row in dataset._rows[start:stop]):
            raise ValueError("Choose a hand window within one subtask")
        if dataset._source_stride != alignment.state_stride:
            raise ValueError("Unexpected sampling stride in the hand loader")
        index = dataset._valid_starts.index(start)
    else:
        # Robot sample_stride changes the start index only. Give this private
        # loader exactly the aligned rows so its FK and normalization run once.
        dataset._rows_cache = rows
        index = 0
    episode = dataset._episodes[rows[0]["episode_index"]]
    timing["cameras"] = [
        {
            "key": camera,
            "video": str(dataset._video_path(episode, camera)),
            "video_offset_s": episode.get(f"videos/{camera}/from_timestamp", 0.0),
        }
        for camera in recipe.cameras
    ]
    sample = dataset[index]
    # Some loaders randomly choose a paraphrase. Use a stable task description
    # for repeatable requests, independently of the model's sampling seed.
    task = dataset._tasks[rows[0]["task_index"]]
    if domain == "hand_pose":
        task = dataset._subtasks.get(rows[0].get("subtask_index", -1), task)
    sample["ai_caption"] = next((part.strip() for part in task.split(" | ") if part.strip()), "")
    forward_inputs.save_window(
        dataset, sample, rows, recipe.cameras[0], output, seed, num_inference_steps, alignment=timing
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=RECIPES)
    parser.add_argument("root", type=Path, help="Local LeRobot directory")
    parser.add_argument("output", type=Path, help="New directory for the prepared inputs")
    parser.add_argument("--start-index", type=int, default=0, help="First camera row before resampling")
    parser.add_argument("--steps", type=int, default=forward_inputs.STEPS, help="Action count at the prepared rate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=35)
    args = parser.parse_args()
    try:
        prepare(args.domain, args.root, args.output, args.start_index, args.steps, args.seed, args.num_inference_steps)
    except (ValueError, KeyError, OSError, OverflowError) as exc:
        parser.error(str(exc))
