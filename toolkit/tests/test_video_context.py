# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import pytest

from cosmos_toolkit import Context, ToolkitError


def test_missing_video_provider_is_optional(runtime):
    context = Context(runtime)
    assert context.media is not None
    with pytest.raises(ToolkitError, match="Install the video plugin") as error:
        _ = context.video
    assert (error.value.code, error.value.exit_code) == ("configuration", 3)
