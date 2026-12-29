# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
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


@pytest.fixture
def expiring_probe(monkeypatch):
    """Advance the job clock only once FFprobe is running and can be cancelled."""
    spawn = asyncio.create_subprocess_exec
    probes = []

    async def launch(program, *args, **kwargs):
        if args == ("-version",):
            return await spawn("/bin/echo", program, "version 4.4", **kwargs)
        assert program == "ffprobe"
        process = await spawn("/bin/sleep", "10", **kwargs)
        probes.append(process)
        loop = asyncio.get_running_loop()
        clock = loop.time
        monkeypatch.setattr(loop, "time", lambda: clock() + 3600)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    return probes
