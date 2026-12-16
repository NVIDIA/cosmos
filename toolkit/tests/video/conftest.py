# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def video_plugin(isolated, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "plugins/video/src"
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", str(source))
    monkeypatch.syspath_prepend(str(source))


@pytest.fixture
def system_ffmpeg():
    if not all(shutil.which(name) for name in ("ffmpeg", "ffprobe")):
        pytest.skip("Requires system ffmpeg and ffprobe")


@pytest.fixture
def processing(video_plugin):
    from cosmos_video import processing

    return processing
