# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import io
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from cosmos_toolkit import video_processing as video

av = pytest.importorskip("av")
CLIP = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"


def test_probe_and_chunk_preserve_frames():
    if not shutil.which("ffmpeg"):
        pytest.skip("chunking requires ffmpeg on PATH")
    info = video.probe(CLIP)
    assert (info.width, info.height, info.playback_fps) == (832, 480, 24)
    assert info.duration == pytest.approx(50 / 24)
    lengths = []
    for data in video.chunk(CLIP, 1):
        with av.open(io.BytesIO(data)) as reader:
            frames = list(reader.decode(video=0))
            assert frames[0].time == pytest.approx(0)
            lengths.append(len(frames))
    assert lengths == [24, 24, 2]


def test_fractional_playback_rate(tmp_path):
    path = tmp_path / "fractional.mp4"
    rate = Fraction(30000, 1001)
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream("mpeg4", rate=rate)
        stream.width = stream.height = 16
        for i in range(3):
            frame = av.VideoFrame(16, 16, "yuv420p")
            frame.pts = i
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            writer.mux(stream.encode(frame))
        writer.mux(stream.encode(None))
    assert video.probe(path).playback_fps == rate
