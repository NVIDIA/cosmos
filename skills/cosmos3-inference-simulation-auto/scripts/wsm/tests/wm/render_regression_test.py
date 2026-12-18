# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Render the bundled RDS-HQ scene end to end and compare the F-theta frames with goldens.

Opt-in with RUN_RENDER_TESTS=1. Runs on any OpenGL the renderer supports:
NVIDIA EGL, Mesa llvmpipe EGL, or macOS CGL. Goldens are frames decoded from
the MP4s, compared on coarse blocks so rasterizer differences (anti-aliasing,
one-pixel line edges) pass while missing layers, wrong cameras or misplaced
geometry fail. UPDATE_RENDER_GOLDENS=1 rewrites the goldens;
RENDER_TEST_OUTPUT_DIR=<dir> keeps the rendered frames for inspection.
"""

import os
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import pytest

WSM_ROOT = Path(__file__).resolve().parents[2]
SCENE = WSM_ROOT / "examples" / "rds_hq"
GOLDENS = Path(__file__).resolve().parent / "goldens" / "render"
CLIP_ID = "0d7766e8-25ed-11ef-8715-00044baf7cbc_1717889548967272_1717889568967272"
CAMERA = "camera_front_wide_120fov"
WIDTH, HEIGHT = 320, 180
RENDER_FPS = 1  # every 30th pose: frames 0 s, 1 s, 2 s
FRAME_COUNT = 3
# 100 degree horizontal field of view at the example's native 1920x1080.
PINHOLE_INTRINSIC = np.array([805.5, 805.5, 960.0, 540.0, 1920.0, 1080.0], dtype=np.float32)

BLOCK = 8  # pixels per comparison block side
BLOCK_TOLERANCE = 48  # max per-channel difference of a block mean
MAX_BAD_BLOCK_FRACTION = 0.03
MAX_MEAN_ABS_DIFFERENCE = 6.0
COVERAGE_RELATIVE_TOLERANCE = 0.15

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(os.environ.get("RUN_RENDER_TESTS") != "1", reason="set RUN_RENDER_TESTS=1 to render"),
]


def _scene_with_pinhole(root: Path) -> Path:
    """Link the bundled scene and add a pinhole calibration for the front camera."""
    from cosmos_auto.wm.wds_utils import write_to_tar

    scene = root / "scene"
    scene.mkdir()
    for component in SCENE.iterdir():
        if component.is_dir():
            (scene / component.name).symlink_to(component, target_is_directory=True)
    write_to_tar(
        {"__key__": CLIP_ID, f"pinhole_intrinsic.{CAMERA}.npy": PINHOLE_INTRINSIC},
        scene / "pinhole_intrinsic" / f"{CLIP_ID}.tar",
    )
    return scene


def _config(scene: Path, output: Path, camera_type: str):
    from hydra import compose, initialize_config_module

    resolution = f"[{WIDTH},{HEIGHT}]"
    with initialize_config_module(config_module="cosmos_auto.wm.conf", version_base=None):
        return compose(
            config_name="render",
            overrides=[
                f"input_root={scene}",
                f"output_root={output}",
                "version=v4",
                "s3_spec=no_upload",
                f"camera_type={camera_type}",
                f"camera_spec.camera_list=[{CAMERA}]",
                "input_fps_spec.input_pose_fps=30",
                "resolution_spec=resize_1280x720",
                f"resolution_spec.camera_model_resolution={resolution}",
                f"resolution_spec.cosmos_resolution={resolution}",
                f"output_frame_spec.target_render_fps={RENDER_FPS}",
                f"output_frame_spec.target_chunk_frame={FRAME_COUNT}",
                "output_frame_spec.overlap_frame=0",
                "output_frame_spec.max_chunk=1",
            ],
        )


def _block_means(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame.astype(np.float32), (WIDTH // BLOCK, HEIGHT // BLOCK), interpolation=cv2.INTER_AREA)


def _coverage(frame: np.ndarray) -> float:
    return float((frame.max(axis=-1) > 32).mean())


def _compare(actual: np.ndarray, golden: np.ndarray, name: str) -> None:
    block_difference = np.abs(_block_means(actual) - _block_means(golden)).max(axis=-1)
    bad_blocks = float((block_difference > BLOCK_TOLERANCE).mean())
    mean_difference = float(np.abs(actual.astype(np.float32) - golden.astype(np.float32)).mean())
    actual_coverage, golden_coverage = _coverage(actual), _coverage(golden)
    report = (
        f"{name}: bad blocks {bad_blocks:.3f} (max {MAX_BAD_BLOCK_FRACTION}), "
        f"mean |diff| {mean_difference:.2f} (max {MAX_MEAN_ABS_DIFFERENCE}), "
        f"coverage {actual_coverage:.3f} vs golden {golden_coverage:.3f}"
    )
    print(report)
    assert bad_blocks <= MAX_BAD_BLOCK_FRACTION, report
    assert mean_difference <= MAX_MEAN_ABS_DIFFERENCE, report
    assert abs(actual_coverage - golden_coverage) <= COVERAGE_RELATIVE_TOLERANCE * golden_coverage, report


@pytest.mark.parametrize("camera_type", ["ftheta", "pinhole"])
def test_bundled_scene_renders_like_goldens(camera_type: str, tmp_path: Path) -> None:
    from cosmos_auto.wm.cli import _render_sample_hdmap_v4_impl

    output = tmp_path / "output"
    cfg = _config(_scene_with_pinhole(tmp_path), output, camera_type)
    _render_sample_hdmap_v4_impl(CLIP_ID, cfg)

    video = output / "world_scenario" / f"{camera_type}_{CAMERA}" / f"{CLIP_ID}_0.mp4"
    assert video.is_file()
    frames = iio.imread(video, plugin="FFMPEG")
    assert frames.shape == (FRAME_COUNT, HEIGHT, WIDTH, 3)
    assert iio.immeta(video, plugin="FFMPEG")["fps"] == pytest.approx(RENDER_FPS)

    keep = os.environ.get("RENDER_TEST_OUTPUT_DIR")
    for index, frame in enumerate(frames):
        name = f"{camera_type}_{index}.png"
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            iio.imwrite(Path(keep) / name, frame)
        if camera_type == "pinhole":
            # No pinhole goldens yet: world-space triangles with only some vertices
            # behind the camera are projected mirrored (the pinhole shader divides by
            # depth itself and emits w=1, so GL never clips them), and road markings
            # crossing the camera plane cover much of the frame.
            continue
        if os.environ.get("UPDATE_RENDER_GOLDENS") == "1":
            GOLDENS.mkdir(parents=True, exist_ok=True)
            iio.imwrite(GOLDENS / name, frame)
        _compare(frame, iio.imread(GOLDENS / name), name)
