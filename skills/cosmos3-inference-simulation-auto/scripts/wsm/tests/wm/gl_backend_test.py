# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The gl_backend option keeps EGL on Linux and selects CGL on macOS."""

from unittest import mock

import pytest

from cosmos_auto.wm import graphics_utils
from cosmos_auto.wm.graphics_utils import create_standalone_context, resolve_gl_backend

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(("platform", "expected"), [("linux", "egl"), ("darwin", "cgl")])
def test_auto_follows_the_platform(platform: str, expected: str) -> None:
    with mock.patch.object(graphics_utils.sys, "platform", platform):
        assert resolve_gl_backend("auto") == expected
        assert resolve_gl_backend("egl") == "egl"


def test_cgl_is_macos_only_and_names_are_checked() -> None:
    with mock.patch.object(graphics_utils.sys, "platform", "linux"):
        with pytest.raises(ValueError, match="requires macOS"):
            resolve_gl_backend("cgl")
    with pytest.raises(ValueError, match="Invalid gl_backend"):
        resolve_gl_backend("osmesa")


def test_egl_context_uses_the_assigned_device() -> None:
    with mock.patch.object(graphics_utils, "moderngl") as moderngl:
        create_standalone_context("egl", 3)
    moderngl.create_context.assert_called_once_with(
        standalone=True, backend="egl", libgl="libGL.so.1", libegl="libEGL.so.1", device_index=3
    )


def test_cgl_context_requests_a_core_profile() -> None:
    with mock.patch.object(graphics_utils, "moderngl") as moderngl:
        create_standalone_context("cgl", 0)
    moderngl.create_context.assert_called_once_with(standalone=True, require=330)
