# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prepare a single aligned observation and action window for the Action plugin."""

import json
import math

STEPS = 16
TOLERANCE_S = 1e-4


def recording_rate(info, camera):
    feature = info.get("features", {}).get(camera, {})
    if feature.get("dtype") != "video":
        raise ValueError(f"Expected a video for {camera}")
    fps = info.get("fps")
    if type(fps) not in (int, float) or not float(fps).is_integer() or fps <= 0:
        raise ValueError("Expected a positive whole-number recording rate")
    if feature.get("info", {}).get("video.fps", fps) != fps:
        raise ValueError("Video and state rates differ. Align them before preparing actions")
    return int(fps)


def check_timestamps(times, fps, steps=STEPS):
    if len(times) != steps + 1:
        raise ValueError(f"Need {steps + 1} observations for {steps} actions")
    for i, timestamp in enumerate(times):
        if (
            timestamp is None
            or not math.isfinite(timestamp)
            or not math.isclose(timestamp, times[0] + i / fps, rel_tol=0, abs_tol=TOLERANCE_S)
        ):
            raise ValueError(f"Expected consecutive observations at {fps} Hz at offset {i}")


def check_window(rows, fps, steps=STEPS):
    check_timestamps([r["timestamp"] for r in rows], fps, steps)
    first = rows[0]
    for i, row in enumerate(rows):
        if row["episode_index"] != first["episode_index"] or row["task_index"] != first["task_index"]:
            raise ValueError("The window crosses an episode or task boundary")
        if row["frame_index"] != first["frame_index"] + i:
            raise ValueError(f"Expected consecutive frames at offset {i}")


def write_inputs(output, image, actions, provenance, *, domain, view, fps, prompt, seed, num_inference_steps):
    if not prompt.strip() or num_inference_steps <= 0:
        raise ValueError("Provide a task description and a positive diffusion step count")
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
    if len(actions) > STEPS:
        request["chain"] = True
    output.mkdir(parents=True, exist_ok=False)
    image.save(request["image"])
    (output / "actions.json").write_text(values + "\n")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output / "request.json").write_text(json.dumps(request, indent=2) + "\n")


def prepare_lerobot(root, output, start, seed, num_inference_steps, *, loader, camera, read_rate, steps=STEPS):
    if steps < STEPS:
        raise ValueError(f"Need at least {STEPS} actions")
    if start < 0:
        raise ValueError("Use a nonnegative start index")
    root = root.resolve()
    info = json.loads((root / "meta/info.json").read_text())
    fps = read_rate(info)

    from cosmos_framework.datasets.generator.action.utils.domain_utils import get_action_dim
    from PIL import Image

    dataset = loader(
        root=str(root),
        fps=fps,
        chunk_length=steps,
        mode="forward_dynamics",
        sample_stride=1,
        action_normalization="quantile",
        tolerance_s=TOLERANCE_S,
    )
    # Both Framework loaders slice these rows at unit stride before decoding video.
    rows = dataset._rows[start : start + steps + 1]
    check_window(rows, fps, steps)
    sample = dataset[start]
    actions, video = sample["action"], sample["video"]
    width = get_action_dim(dataset.domain_name)
    if dataset.action_dim != width or actions.shape != (steps, width):
        raise ValueError(f"{dataset.domain_name} action shape disagrees with the domain registry")
    if video.shape[:2] != (3, steps + 1):
        raise ValueError("Expected one RGB frame per observation")
    episode = dataset._episodes[rows[0]["episode_index"]]
    provenance = {
        "dataset": str(root),
        "source": info.get("source_summary"),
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
    # The loader already normalized the actions. Values outside the quantiles are valid.
    write_inputs(
        output,
        Image.fromarray(video[:, 0].permute(1, 2, 0).numpy()),
        actions.tolist(),
        provenance,
        domain=dataset.domain_name,
        view=dataset.viewpoint,
        fps=fps,
        prompt=sample["ai_caption"],
        seed=seed,
        num_inference_steps=num_inference_steps,
    )
