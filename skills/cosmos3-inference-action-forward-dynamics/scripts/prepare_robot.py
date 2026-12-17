# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare a time-aligned LeRobot window using Cosmos Framework's robot loaders."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import forward_inputs


class Recipe(NamedTuple):
    robot_type: str
    fps: int
    cameras: tuple[str, ...]


RECIPES = {
    "robomind-ur": Recipe("ur_1rgb", 10, ("observation.images.camera_top",)),
    "fractal": Recipe("google_robot", 3, ("observation.images.image",)),
}


def load_dataset(domain, **kwargs):
    if domain == "robomind-ur":
        from cosmos_framework.data.generator.action.datasets.robomind_ur_dataset import RoboMINDURDataset

        return RoboMINDURDataset(**kwargs)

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


def alignment_for(root, domain, info):
    recipe = RECIPES[domain]
    if info.get("robot_type") != recipe.robot_type:
        raise ValueError(f"Expected a {recipe.robot_type} recording for {domain}")
    for camera in recipe.cameras:
        source_fps = forward_inputs.recording_rate(info, camera)
    if source_fps % recipe.fps:
        raise ValueError(f"Cannot sample {source_fps} Hz at {recipe.fps} Hz without interpolation")
    stride = source_fps // recipe.fps
    if domain == "fractal" and info.get("total_episodes") == 1 and info.get("total_frames") == 37:
        # Only this packaged clip starts one observation late (public episode 12202).
        # Its last frame is from a different scene. State 37 is outside the episode.
        video = root / "videos/observation.images.image/chunk-000/file-000.mp4"
        if video.is_file() and digest(video) == "6e45459dc96a700bbe77e99a749ca15bd90d963eb732d588534549bbcc00b153":
            if (
                digest(root / "data/chunk-000/file-000.parquet")
                != "d915eec9c31631c064cee66ed5884b5c73241b03ddff158aa5a38bbcf91f8fc2"
            ):
                raise ValueError("Check the Fractal video and state pairing before preparing actions")
            return Alignment(1, 1, 1)
    return Alignment(stride, stride)


def aligned_window(rows, start, steps, fps, alignment, *, float32=False):
    """Select observations first. Subsampling the resulting pose deltas loses motion."""
    state_stride, video_stride, offset = alignment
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
    rows, timing = aligned_window(
        dataset._rows,
        start,
        steps,
        info["fps"],
        alignment,
        float32=info["features"].get("timestamp", {}).get("dtype") == "float32",
    )
    # Framework sample_stride changes the start index only. Give this private
    # loader exactly the aligned rows so its FK and normalization run once.
    dataset._rows_cache = rows
    sample = dataset[0]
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
