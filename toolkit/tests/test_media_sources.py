# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import pytest

from cosmos_toolkit.contracts import Context, ToolkitError


@pytest.mark.parametrize("source", ["https://", "http://[broken", "https://site:bad/v.mp4"])
def test_invalid_web_reference(runtime, source):
    with pytest.raises(ToolkitError) as exc:
        Context(runtime).media.scheme(source)
    assert (exc.value.code, exc.value.exit_code) == ("invalid_input", 2)


def test_classify_without_reading_media(runtime):
    media = Context(runtime).media
    assert media.scheme("HTTPS://media.example/clip.mp4?token=a%2Fb") == "https"
    assert media.scheme("data:video/mp4;base64," + "A" * 100_000) == "data"
    assert media.scheme("s3://bucket/clip.mp4") == "s3"


def test_local_media_path_and_type(runtime, tmp_path, monkeypatch):
    media = Context(runtime).media
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "clip #1.MP4"
    path.touch()
    source = "~/clip #1.MP4"
    assert media.scheme(source) == ""
    assert media.local_file(source, "video") == (path, "video/mp4")
    for invalid_source, kind in [(source, "image"), (str(tmp_path / "gone.mp4"), "video")]:
        with pytest.raises(ToolkitError) as exc:
            media.local_file(invalid_source, kind)
        assert (exc.value.code, exc.value.exit_code) == ("invalid_input", 2)
