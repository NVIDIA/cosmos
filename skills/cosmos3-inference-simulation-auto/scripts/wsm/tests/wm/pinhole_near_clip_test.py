"""Pinhole world-space triangles that cross the camera plane must be clipped, not mirrored."""

import os

import numpy as np
import pytest

from cosmos_auto.wm.camera.pinhole import PinholeCamera
from cosmos_auto.wm.graphics_utils import WorldSpaceTriangles, render_geometries

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(
        "1" not in (os.environ.get("RUN_GPU_TESTS"), os.environ.get("RUN_RENDER_TESTS")),
        reason="set RUN_GPU_TESTS=1 or RUN_RENDER_TESTS=1 to render",
    ),
]

WIDTH, HEIGHT = 128, 96
FX, FY, CX, CY = 80.0, 80.0, 64.0, 48.0
CAMERA_HEIGHT_M = 1.5  # camera y points down, so the road is the plane y = +1.5
HALF_WIDTH_M = 3.0
BEHIND_M, AHEAD_M = -10.0, 30.0


def _road_triangles():
    """A road strip from 10 m behind the camera to 30 m ahead, as two triangles.

    The first triangle has two vertices behind the camera (it clips to a
    triangle), the second has one (it clips to a quad).
    """
    y = CAMERA_HEIGHT_M
    back_left = [-HALF_WIDTH_M, y, BEHIND_M]
    back_right = [HALF_WIDTH_M, y, BEHIND_M]
    front_right = [HALF_WIDTH_M, y, AHEAD_M]
    front_left = [-HALF_WIDTH_M, y, AHEAD_M]
    return np.array([back_left, back_right, front_right, back_left, front_right, front_left])


def _ray_cast_road_mask():
    """Pixels whose center ray hits the visible part of the road strip."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    ray_x = (u - CX) / FX
    ray_y = (v - CY) / FY
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(ray_y > 0, CAMERA_HEIGHT_M / ray_y, np.inf)
    return (depth <= AHEAD_M) & (np.abs(depth * ray_x) <= HALF_WIDTH_M)


def test_road_crossing_the_camera_plane_matches_a_ray_cast():
    camera = PinholeCamera(FX, FY, CX, CY, WIDTH, HEIGHT, device="cpu")
    vertices = _road_triangles()
    road = WorldSpaceTriangles(
        vertices=vertices,
        colors=np.ones_like(vertices),
        camera_model=camera,
    )
    road.set_world_to_camera(np.eye(4))

    image = render_geometries(
        [road],
        HEIGHT,
        WIDTH,
        100.0,
        depth_gradient=False,
        multi_sample=1,
        use_cache=False,
    )

    rendered = image.max(axis=-1) > 0
    expected = _ray_cast_road_mask()
    # Without clipping, the parts behind the camera are drawn mirrored above the
    # horizon and over most of the frame. With it, only edge pixels may differ.
    assert not rendered[: int(CY)].any(), "road drawn above the horizon"
    mismatch = np.mean(rendered != expected)
    assert mismatch < 0.01, f"{mismatch:.1%} of pixels differ from the ray-cast road"
