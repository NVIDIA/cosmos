# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local frame I/O for tools that need to inspect or concatenate predicted clips."""

import base64
import os
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from cosmos_toolkit import ToolkitError

from .processing import inspect_video as inspect
from .sampling import capture, local_command, version_async

API_VERSION = 1
__all__ = ["API_VERSION", "check_inspection", "check_chain", "inspect", "prepare"]


async def check_inspection():
    """Require a supported ffprobe independently of the encoding tools."""
    await version_async("ffprobe")


async def _ffmpeg(*args):
    try:
        await capture(*local_command("ffmpeg", "-nostdin", "-xerror", "-n", *args))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ToolkitError(
            "backend_error", "Could not decode or join the predicted video", 6
        ) from exc


async def probe():
    """Test ordinary video I/O without requiring the optional PNG codecs."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "test.mp4"
        # A single gray YUV420 frame works on minimal builds without lavfi or PNG.
        frame = Path(folder) / "frame.raw"
        frame.write_bytes(bytes([128]) * (32 * 32 * 3 // 2))
        await _ffmpeg(
            "-f",
            "image2",
            "-c:v",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            "32x32",
            "-i",
            frame,
            "-frames:v",
            "1",
            "-c:v",
            "mpeg4",
            path,
        )
        info = await inspect(path)
        if info.frames != 1:
            raise ToolkitError("configuration", "Unexpected frame count in local video probe", 3)
        return {"codec": info.codec, "frames": info.frames}


async def _encode(folder, fps, target):
    await _ffmpeg(
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        folder / "%d.png",
        "-an",
        "-c:v",
        "mpeg4",
        "-q:v",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "mp4",
        target,
    )


async def _decode(path, folder, limit, sync):
    await _ffmpeg(
        "-f",
        "mov",
        "-i",
        path,
        "-map",
        "0:V:0",
        *sync,
        # Keep brightness stable over successive YUV-to-RGB conversions.
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int+bicubic",
        "-frames:v",
        str(limit),
        "-start_number",
        "0",
        folder / "%d.png",
    )


async def check_chain(fps: int):
    """Exercise the PNG and MPEG-4 codecs at the requested rate before inference."""
    version = await version_async("ffmpeg")
    sync = ("-fps_mode", "passthrough") if version.supports_fps_mode else ("-vsync", "0")
    try:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # A black 32x32 RGB PNG. No Python image library is needed by this plugin.
            image = folder / "0.png"
            image.write_bytes(
                base64.b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGUlEQVR4nO3BMQEAAADCoPVP7WENoAAAAG4MIAABt9NlCQAAAABJRU5ErkJggg=="
                )
            )
            clip = folder / "test.mp4"
            await _encode(folder, fps, clip)
            image.unlink()
            await _decode(clip, folder, 1, sync)
            if image.stat().st_size:
                return sync
    except (ToolkitError, OSError):
        pass
    raise ToolkitError("configuration", "Chaining requires FFmpeg with PNG and MPEG-4 support", 3)


class FrameSequence:
    """A sequence in a caller-owned temporary directory. Use prepare() to create it."""

    def __init__(self, folder, fps, sync):
        self.folder = folder
        self.fps = fps
        self._sync = sync
        self._count = 0
        self._size = None

    async def append(self, video: Path, *, expected: int, start: int, stop: int) -> Path:
        """Verify the clip length, keep frames [start, stop) and return the last PNG."""
        if not 0 <= start < stop <= expected:
            raise ValueError("Invalid frame interval")
        with TemporaryDirectory(dir=self.folder) as tmp:
            decoded = Path(tmp)
            await _decode(video, decoded, expected + 1, self._sync)
            if len(list(decoded.glob("*.png"))) != expected:
                raise ToolkitError("backend_error", f"Expected {expected} predicted frames", 6)
            dimensions = self._size
            for i in range(expected):
                frame = decoded / f"{i}.png"
                # The PNG encoder writes width and height in the first IHDR chunk.
                with frame.open("rb") as stream:
                    header = stream.read(24)
                if len(header) != 24 or header[12:16] != b"IHDR":
                    raise ToolkitError("backend_error", "Invalid decoded frame", 6)
                size = struct.unpack(">II", header[16:24])
                if dimensions is not None and dimensions != size:
                    raise ToolkitError("backend_error", "Inconsistent predicted frame sizes", 6)
                dimensions = size

            # Move frames only after validating the entire clip, including the unused tail.
            moved = []
            try:
                for i in range(start, stop):
                    dest = self.folder / f"{self._count + len(moved)}.png"
                    (decoded / f"{i}.png").rename(dest)
                    moved.append(dest)
            except OSError:
                # These files are private to this sequence, not published outputs.
                for frame in moved:
                    frame.unlink(missing_ok=True)
                raise
            self._size = dimensions
            self._count += len(moved)
        return self.folder / f"{self._count - 1}.png"

    async def encode(self, target: Path):
        """Write the selected frames to a new silent MP4."""
        try:
            with TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / "joined.mp4"
                await _encode(self.folder, self.fps, staged)
                os.link(staged, target)
        except FileExistsError as exc:
            raise ToolkitError("invalid_input", "Choose a new output file", 2) from exc
        except OSError as exc:
            raise ToolkitError(
                "output_write", "Could not publish video. Check hard link support and free space"
            ) from exc


async def prepare(folder: Path, fps: int) -> FrameSequence:
    """Check codec support and create a new staging directory for the sequence."""
    sync = await check_chain(fps)
    folder.mkdir()
    return FrameSequence(folder, fps, sync)
