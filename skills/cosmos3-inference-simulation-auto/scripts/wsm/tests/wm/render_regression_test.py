# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Render the bundled RDS-HQ scene end to end and compare the F-theta frames with goldens.

Opt-in with RUN_RENDER_TESTS=1. Runs on any OpenGL the renderer supports:
NVIDIA EGL, Mesa llvmpipe EGL, or macOS CGL. The goldens are the rasterized
frames, before MP4 encoding. Two checks guard them:

- Coarse blocks, so rasterizer differences (anti-aliasing, one-pixel line
  edges) pass while a wrong camera or misplaced geometry fails.
- Per-layer pixel counts: pixels drawn in each layer's palette colors (read
  from the renderer's color config) must match the goldens within a relative
  tolerance, so a render missing any single layer fails.

The MP4 is compared with the rendered frames. UPDATE_RENDER_GOLDENS=1 rewrites
the goldens; RENDER_TEST_OUTPUT_DIR=<dir> keeps the rendered frames for inspection.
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
# Every 30th pose, 0 s to 8 s. Crosswalks, wait lines, road-marking arrows and
# traffic lights with a known state come into view from 4 s on.
RENDER_FPS = 1
FRAME_COUNT = 9
# 100 degree horizontal field of view at the example's native 1920x1080.
PINHOLE_INTRINSIC = np.array([805.5, 805.5, 960.0, 540.0, 1920.0, 1080.0], dtype=np.float32)

BLOCK = 8  # pixels per comparison block side
BLOCK_TOLERANCE = 48  # max per-channel difference of a block mean
MAX_BAD_BLOCK_FRACTION = 0.03
MAX_MEAN_ABS_DIFFERENCE = 6.0
COVERAGE_RELATIVE_TOLERANCE = 0.15

LAYER_COLOR_TOLERANCE = 2  # max per-channel difference from a palette color
LAYER_RELATIVE_TOLERANCE = 0.25  # a missing layer drops to 0 pixels
MIN_LAYER_PIXELS = 100  # every layer must be in view in the goldens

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


def _record_rendered_frames(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Keep every frame the rasterizer returns, before resizing and MP4 encoding."""
    from cosmos_auto.wm import cli

    frames = []
    render = cli.render_geometries

    def record(*args, **kwargs):
        frame = render(*args, **kwargs)
        frames.append(frame.copy())
        return frame

    monkeypatch.setattr(cli, "render_geometries", record)
    return frames


def _layer_colors() -> dict[str, list[list[int]]]:
    """Palette colors that only one layer draws, in the color versions the WMv4 renderer uses."""
    from cosmos_auto.wm.bbox_utils import load_bbox_colors
    from cosmos_auto.wm.laneline_utils import LANELINE_TYPE_TO_RGB
    from cosmos_auto.wm.minimap_utils import (
        load_hdmap_colors,
        load_road_marking_colors,
        load_sign_colors,
        load_traffic_light_colors,
    )
    from cosmos_auto.wm.road_boundary_utils import _load_color_config

    hdmap = load_hdmap_colors("v3")
    road_boundaries, _ = _load_color_config()
    return {
        # Gradient end colors of the box faces; the gray box edges are shared with traffic lights.
        "bounding boxes": [color for gradient in load_bbox_colors("v3").values() for color in gradient],
        "lane lines": list(LANELINE_TYPE_TO_RGB.values()),
        "road boundaries": [group["rgb"] for group in road_boundaries.values()],
        "road markings": [*load_road_marking_colors("v4").values(), hdmap["road_markings"]],
        # Signal states only: the grays (housing, back, edges, unknown state) are
        # shared with box edges and with anti-aliased white or gray edges.
        "traffic lights": [rgb for rgb in load_traffic_light_colors("v4").values() if len(set(rgb)) > 1],
        "traffic signs": [*load_sign_colors("v4").values(), hdmap["traffic_signs"]],
        "poles": [hdmap["poles"]],
        "wait lines": [hdmap["wait_lines"]],
        "crosswalks": [hdmap["crosswalks"]],
    }


def _layer_pixels(frames: list[np.ndarray]) -> dict[str, int]:
    pixels = np.stack(frames).astype(np.int16)
    counts = {}
    for layer, colors in _layer_colors().items():
        drawn = np.zeros(pixels.shape[:-1], dtype=bool)
        for color in colors:
            drawn |= (np.abs(pixels - np.array(color, dtype=np.int16)) <= LAYER_COLOR_TOLERANCE).all(axis=-1)
        counts[layer] = int(drawn.sum())
    return counts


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


def _compare_layers(actual_frames: list[np.ndarray], golden_frames: list[np.ndarray]) -> None:
    actual, golden = _layer_pixels(actual_frames), _layer_pixels(golden_frames)
    report = "layer pixels (actual vs golden): " + ", ".join(
        f"{layer} {actual[layer]} vs {golden[layer]}" for layer in golden
    )
    print(report)
    for layer, expected in golden.items():
        assert expected >= MIN_LAYER_PIXELS, f"goldens barely show {layer}; {report}"
        assert abs(actual[layer] - expected) <= LAYER_RELATIVE_TOLERANCE * expected, f"{layer}; {report}"


@pytest.mark.parametrize("camera_type", ["ftheta", "pinhole"])
def test_bundled_scene_renders_like_goldens(camera_type: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_auto.wm.cli import _render_sample_hdmap_v4_impl

    rendered = _record_rendered_frames(monkeypatch)
    output = tmp_path / "output"
    cfg = _config(_scene_with_pinhole(tmp_path), output, camera_type)
    _render_sample_hdmap_v4_impl(CLIP_ID, cfg)

    video = output / "world_scenario" / f"{camera_type}_{CAMERA}" / f"{CLIP_ID}_0.mp4"
    assert video.is_file()
    frames = iio.imread(video, plugin="FFMPEG")
    assert frames.shape == (FRAME_COUNT, HEIGHT, WIDTH, 3)
    assert iio.immeta(video, plugin="FFMPEG")["fps"] == pytest.approx(RENDER_FPS)
    assert len(rendered) == FRAME_COUNT
    for index, (frame, raw) in enumerate(zip(frames, rendered)):
        # The output step resizes the camera-model size (319 px wide for F-theta) like this.
        expected = cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        _compare(frame, expected, f"{camera_type}_{index} mp4 vs rendered")

    keep = os.environ.get("RENDER_TEST_OUTPUT_DIR")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        for index, raw in enumerate(rendered):
            iio.imwrite(Path(keep) / f"{camera_type}_{index}.png", raw)
    if camera_type == "pinhole":
        # No pinhole goldens yet: world-space triangles with only some vertices
        # behind the camera are projected mirrored (the pinhole shader divides by
        # depth itself and emits w=1, so GL never clips them), and road markings
        # crossing the camera plane cover much of the frame.
        return

    goldens = []
    for index, raw in enumerate(rendered):
        golden = GOLDENS / f"ftheta_{index}.png"
        if os.environ.get("UPDATE_RENDER_GOLDENS") == "1":
            GOLDENS.mkdir(parents=True, exist_ok=True)
            iio.imwrite(golden, raw)
        goldens.append(iio.imread(golden))
        _compare(raw, goldens[-1], golden.name)
    _compare_layers(rendered, goldens)
