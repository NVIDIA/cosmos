# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import subprocess
import wave
from pathlib import Path

import pytest
from cosmos_video import sample_frames

from cosmos_toolkit import ToolkitError


@pytest.mark.parametrize("program", ["ffmpeg", "ffprobe"])
@pytest.mark.parametrize("found", ["unavailable", "3.4"])
def test_dependency(monkeypatch, tmp_path, program, found):
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("ffmpeg", "ffprobe"):
        if name == program and found == "unavailable":
            continue
        binary = tmp_path / name
        version = found if name == program else "4.4"
        binary.write_text(f"#!/bin/sh\necho '{name} version {version}'\n")
        binary.chmod(0o755)
    with pytest.raises(ToolkitError, match=rf"{program} requires 4.4.*{found}") as error:
        list(sample_frames("missing.mp4", 4))
    assert error.value.exit_code == 3


def test_invalid_media(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"invalid")
    with pytest.raises(ToolkitError, match="Could not decode") as error:
        list(sample_frames(path, 4))
    assert error.value.exit_code == 2
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", ""))
        audio.writeframes(bytes(800))
    with pytest.raises(ToolkitError, match="no video frames") as error:
        list(sample_frames(path, 4))
    assert error.value.exit_code == 2


def test_rotated_variable_rate_video(tmp_path):
    frames = list(sample_frames(Path(__file__).with_name("rotated-vfr.mp4"), 4))
    assert [(i, t) for i, t, _ in frames] == [(0, 0), (2, 0.6)]
    fields = ["-show_entries", "stream=width,height", "-of", "csv=p=0"]
    probe = ["ffprobe", "-v", "error", "-f", "image2", *fields]
    image = tmp_path / "frame.jpg"
    for _, _, jpeg in frames:
        image.write_bytes(jpeg)
        assert subprocess.check_output([*probe, image]).strip() == b"64,96"
