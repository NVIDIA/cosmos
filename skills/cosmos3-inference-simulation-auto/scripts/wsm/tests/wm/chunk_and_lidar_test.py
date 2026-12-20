from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from cosmos_auto.wm import cli, resume_utils
from cosmos_auto.wm.camera.ftheta import FThetaCamera
from cosmos_auto.wm.camera.pinhole import PinholeCamera
from cosmos_auto.wm.chunk_utils import get_expected_chunk_count, get_output_chunk_starts
from cosmos_auto.wm.cli import get_nearest_available_frame_id
from cosmos_auto.wm.config import CosmosAVConfig
from cosmos_auto.wm.wds_utils import get_sample


def make_cfg() -> CosmosAVConfig:
    cfg = CosmosAVConfig(input_root="/input", output_root="/output")
    cfg.camera_spec.camera_list = ["front"]
    cfg.output_frame_spec.target_render_fps = 10
    cfg.output_frame_spec.target_chunk_frame = 100
    cfg.output_frame_spec.overlap_frame = 45
    cfg.output_frame_spec.max_chunk = 3
    return cfg


def make_pose_sample(frame_count: int) -> dict[str, np.ndarray]:
    return {f"{frame_id:06d}.pose.front.npy": np.eye(4) for frame_id in range(frame_count)}


def test_chunk_plan_allows_one_short_final_chunk():
    cfg = make_cfg()
    cfg.allow_short_final_chunk = True

    assert get_output_chunk_starts(50, cfg) == [0]


def test_resume_expected_chunks_follow_actual_clip_length():
    cfg = make_cfg()
    with patch("cosmos_auto.wm.chunk_utils.get_sample", return_value=make_pose_sample(300)):
        assert get_expected_chunk_count("clip", cfg) == 1
    with patch("cosmos_auto.wm.chunk_utils.get_sample", return_value=make_pose_sample(630)):
        assert get_expected_chunk_count("clip", cfg) == 3


def test_lidar_nearest_frame_uses_absolute_timeline_at_clip_end():
    lidar_frame_ids = list(range(0, 300, 3))

    assert get_nearest_available_frame_id(297, lidar_frame_ids) == 297
    assert get_nearest_available_frame_id(299, lidar_frame_ids) == 297


def make_lidar_camera(camera_type: str):
    if camera_type == "pinhole":
        return PinholeCamera(100.0, 100.0, 32.0, 24.0, 64, 48, device="cpu")
    intrinsics = get_sample(str(Path(cli.__file__).parent / "assets" / "default_ftheta_intrinsic.tar"))
    camera = FThetaCamera.from_numpy(intrinsics["ftheta_intrinsic.camera_front_wide_120fov.npy"], device="cpu")
    camera.rescale(64 / camera.width)
    return camera


@pytest.mark.parametrize("camera_type", ["pinhole", "ftheta"])
def test_lidar_depth_projects_float64_points_with_float32_poses(camera_type):
    # LiDAR points become float64 in world space; camera poses may be stored as float32.
    camera = make_lidar_camera(camera_type)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
    sweep = {"xyz": np.array([[0.0, 0.0, 10.0]], dtype=np.float32), "lidar_to_world": np.eye(4)}
    lidar_data = {f"{frame_id:06d}.lidar_raw.npz": sweep for frame_id in range(4)}
    object_info = {f"{frame_id:06d}.all_object_info.json": {} for frame_id in range(4)}
    cfg = make_cfg()
    cfg.camera_type = camera_type
    outputs = []

    with (
        patch.object(cli, "prepare_input", return_value=({"front": poses}, [0], object_info, {"front": camera})),
        patch.object(cli, "get_sample", return_value=lidar_data),
        patch.object(cli, "prepare_output", side_effect=lambda frames, *args: outputs.append(frames)),
    ):
        cli.render_sample_lidar._function("clip", cfg)  # the plain function behind the Ray task

    (depth,) = outputs
    assert depth.shape == (1, camera.height, camera.width, 3)
    # The point 10 m ahead lands on the principal point; depth is scaled by 255 / 75 m.
    cx, cy = camera.intrinsics[:2] if camera_type == "ftheta" else camera.intrinsics[2:4]
    assert abs(int(depth[0, round(cy), round(cx), 0]) - 34) <= 1


def test_resume_accepts_the_chunks_actually_emitted_for_short_clip():
    cfg = make_cfg()
    cfg.allow_short_final_chunk = True
    with patch("cosmos_auto.wm.chunk_utils.get_sample", return_value=make_pose_sample(150)):
        remaining = resume_utils.find_remaining_clip_list(cfg, ["clip"], ["clip_0"])

    assert remaining == []
