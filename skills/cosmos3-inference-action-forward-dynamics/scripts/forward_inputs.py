# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare a single aligned observation and action window for the Action plugin."""

import json
import math
import struct

STEPS = 16
TOLERANCE_S = 1e-4


def recording_rate(info, camera, *, expected_camera_fps=None):
    features = info.get("features")
    feature = features.get(camera) if isinstance(features, dict) else None
    if not isinstance(feature, dict) or feature.get("dtype") != "video":
        raise ValueError(f"Expected a video for {camera}")
    fps = info.get("fps")
    if type(fps) not in (int, float) or not float(fps).is_integer() or fps <= 0:
        raise ValueError("Expected a positive whole-number recording rate")
    metadata = feature.get("info", feature.get("video_info"))
    camera_fps = metadata.get("video.fps") if isinstance(metadata, dict) else None
    if type(camera_fps) not in (int, float):
        raise ValueError(f"Declare video.fps for {camera} before preparing actions")
    if expected_camera_fps is not None:
        if camera_fps != expected_camera_fps:
            raise ValueError(f"Expected video.fps={expected_camera_fps} for {camera} in this example")
    elif camera_fps != fps:
        raise ValueError("Video and state rates differ. Align them before preparing actions")
    return int(fps)


def check_timestamps(times, fps, steps=STEPS, *, first_frame=None, float32=False):
    if len(times) != steps + 1:
        raise ValueError(f"Need {steps + 1} observations for {steps} actions")
    for i, timestamp in enumerate(times):
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
            raise ValueError(f"Invalid timestamp at offset {i}")
        # MP4 timestamps can start anywhere. LeRobot frame zero starts at episode time zero.
        expected = times[0] + i / fps if first_frame is None else (first_frame + i) / fps
        delta = abs(timestamp - expected)
        # Accept the exact float32 representation even late in an episode, without
        # widening the tolerance for other timestamps or accepting an adjacent frame.
        rounded = float32 and timestamp == struct.unpack("f", struct.pack("f", expected))[0]
        if delta >= 0.5 / fps or (delta > TOLERANCE_S and not rounded):
            raise ValueError(f"Expected consecutive observations at {fps} Hz at offset {i}")


def check_window(rows, fps, steps=STEPS, *, float32=False):
    if not rows:
        raise ValueError(f"Need {steps + 1} observations for {steps} actions")
    first = rows[0]
    if type(first["frame_index"]) is not int or first["frame_index"] < 0:
        raise ValueError("Expected a nonnegative episode frame index")
    check_timestamps([r["timestamp"] for r in rows], fps, steps, first_frame=first["frame_index"], float32=float32)
    for i, row in enumerate(rows):
        if row["episode_index"] != first["episode_index"] or row["task_index"] != first["task_index"]:
            raise ValueError("The window crosses an episode or task boundary")
        if row["frame_index"] != first["frame_index"] + i:
            raise ValueError(f"Expected consecutive frames at offset {i}")


def check_inference_steps(num_inference_steps):
    if num_inference_steps <= 0:
        raise ValueError("Provide a positive diffusion step count")


def write_inputs(
    output,
    image,
    actions,
    provenance,
    *,
    domain,
    view,
    fps,
    prompt,
    seed,
    num_inference_steps,
    chunk_steps=STEPS,
    generated_only=False,
):
    if not prompt.strip():
        raise ValueError("Provide a task description")
    output = output.absolute()
    values = json.dumps(actions, allow_nan=False)
    request = {
        "domain": domain,
        "view": view,
        "fps": fps,
        "prompt": prompt,
        "seed": seed,
        "num_inference_steps": num_inference_steps,
        "image": str(output / "observation.png"),
        "actions": str(output / "actions.json"),
        "output": str(output / "vision.mp4"),
    }
    if len(actions) > chunk_steps:
        request["chain"] = True
    if generated_only:
        request["generated_only"] = True
    output.mkdir(parents=True, exist_ok=False)
    image.save(request["image"])
    (output / "actions.json").write_text(values + "\n")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output / "request.json").write_text(json.dumps(request, indent=2) + "\n")


def prepare_lerobot(root, output, start, seed, num_inference_steps, *, loader, camera, read_rate, steps=STEPS):
    check_inference_steps(num_inference_steps)
    if steps < STEPS:
        raise ValueError(f"Need at least {STEPS} actions")
    if start < 0:
        raise ValueError("Use a nonnegative start index")
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"LeRobot directory not found: {root}")
    info = json.loads((root / "meta/info.json").read_text())
    if not isinstance(info, dict) or not info:
        raise ValueError("Expected a metadata object in meta/info.json")
    fps = read_rate(info)

    dataset = loader(
        root=str(root),
        fps=fps,
        chunk_length=steps,
        mode="forward_dynamics",
        sample_stride=1,
        action_normalization="quantile",
        tolerance_s=TOLERANCE_S,
    )
    # UMI and Bridge use one recorded interval per action.
    rows = dataset._rows[start : start + steps + 1]
    timestamp = info["features"].get("timestamp")
    check_window(rows, fps, steps, float32=isinstance(timestamp, dict) and timestamp.get("dtype") == "float32")
    save_window(dataset, dataset[start], rows, camera, output, seed, num_inference_steps)


def save_window(dataset, sample, rows, camera, output, seed, num_inference_steps, *, alignment=None):
    from cosmos_framework.datasets.generator.action.utils.domain_utils import get_action_dim
    from PIL import Image

    steps = len(rows) - 1
    actions, video = sample["action"], sample["video"]
    # The pinned registry has a domain ID for hand_pose but only its loader
    # declares the raw width. The camera-inclusive hand representation is 57D.
    width = 57 if dataset.domain_name == "hand_pose" else get_action_dim(dataset.domain_name)
    if dataset.action_dim != width or actions.shape != (steps, width):
        raise ValueError(f"{dataset.domain_name} action shape disagrees with the domain registry")
    if video.shape[:2] != (3, steps + 1):
        raise ValueError("Expected one RGB frame per observation")
    episode = dataset._episodes[rows[0]["episode_index"]]
    provenance = {
        "dataset": str(dataset._root),
        "source": dataset._info.get("source_summary"),
        "episode_index": rows[0]["episode_index"],
        "task_index": rows[0]["task_index"],
        "camera": camera,
        "video": str(dataset._video_path(episode, camera)),
        "video_offset_s": episode.get(f"videos/{camera}/from_timestamp", 0.0),
        "frame_indices": [r["frame_index"] for r in rows],
        "episode_timestamps_s": [r["timestamp"] for r in rows],
        "action_names": dataset.action_names,
        "normalization": dataset.action_normalization,
    }
    if alignment is not None:
        provenance["alignment"] = alignment
    image = Image.fromarray(video[:, 0].permute(1, 2, 0).numpy())
    if dataset.viewpoint == "concat_view":
        # The video backend rounds each dimension down to a multiple of 16.
        # Keep all three panels and give chained requests the same size.
        size = (image.width // 16 * 16, image.height // 16 * 16)
        provenance["composite_size"] = image.size
        provenance["prepared_size"] = size
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
    # The loader already normalized the actions. Values outside the quantiles are valid.
    write_inputs(
        output,
        image,
        actions.tolist(),
        provenance,
        domain=dataset.domain_name,
        view=dataset.viewpoint,
        fps=int(dataset.fps),
        prompt=sample["ai_caption"],
        seed=seed,
        num_inference_steps=num_inference_steps,
    )
