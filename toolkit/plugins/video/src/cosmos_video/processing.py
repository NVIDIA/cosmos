# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations backed by the system FFmpeg installation."""

import asyncio
import ctypes
import errno
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager, suppress
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import Field

from cosmos_toolkit import Empty, ToolkitError

from .sampling import capture, communicate, local_command, version_async


class VideoInfo(Empty):
    codec: str
    width: int
    height: int
    rotation: int = Field(description="Counterclockwise display rotation in degrees modulo 360")
    fps: float | None
    duration: float | None


class ChunkOutput(Empty):
    paths: list[Path]
    start_timestamps: list[float] = Field(
        description="Seconds from the first source video frame to each part, in the order of paths"
    )


def _source(source: str | Path) -> Path:
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ToolkitError("invalid_input", "Expected a local video file", 2)
    return path


def _probe_args(source):
    return local_command(
        "ffprobe",
        "-select_streams",
        "V:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,duration:stream_side_data_list:format=duration",
        "-of",
        "json",
        str(_source(source)),
    )


@contextmanager
def _probe_errors():
    try:
        yield
    except (ValueError, KeyError, ZeroDivisionError, OSError, subprocess.CalledProcessError) as exc:
        raise ToolkitError("invalid_input", "Could not read video metadata", 2) from exc


async def probe_async(source: str | Path) -> VideoInfo:
    args = _probe_args(source)
    await version_async("ffprobe")
    with _probe_errors():
        return _metadata(await capture(*args))


def _metadata(output, *, empty_message="Input has no video stream"):
    data = json.loads(output)
    if not data["streams"]:
        raise ToolkitError("invalid_input", empty_message, 2)
    video = data["streams"][0]
    rate = video.get("avg_frame_rate", "0/0")
    duration = video.get("duration") or data.get("format", {}).get("duration")
    rotation = next(
        (side["rotation"] for side in video.get("side_data_list", []) if "rotation" in side), 0
    )
    return VideoInfo(
        codec=video["codec_name"],
        width=video["width"],
        height=video["height"],
        rotation=round(rotation) % 360,
        fps=float(Fraction(rate)) if rate not in {"0/0", "0", "N/A"} else None,
        duration=float(duration) if duration not in {None, "N/A"} else None,
    )


async def _encode(
    source: Path, start_us: int, options: list[str], target: Path, *, copy_timestamps: bool = False
) -> None:
    version = await version_async("ffmpeg")
    # FFmpeg 5.1 introduced -fps_mode. Preserve the intervals between decoded frames.
    sync = ["-fps_mode:v", "vfr"] if version.supports_fps_mode else ["-vsync", "vfr"]
    inputs = ["-protocol_whitelist", "file", "-ss", f"{start_us}us", "-i", str(source)]
    if copy_timestamps:
        inputs.insert(0, "-copyts")
    streams = ["-map", "0:V:0", "-an"]
    codecs = ["-c:v", "mpeg4", "-q:v", "3", "-enc_time_base:v", "1:60000"]
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        *inputs,
        *streams,
        *sync,
        *codecs,
        *options,
        target.name,
        cwd=target.parent,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _, stderr = await communicate(process)
    if process.returncode:
        message = stderr.lower()
        if any(
            word in message for word in (b"unknown encoder", b"encoder not found", b"output format")
        ):
            raise ToolkitError(
                "configuration", "FFmpeg needs MPEG-4 video encoding and the requested muxer", 3
            )
        if b"no space left" in message or b"disk quota" in message:
            raise ToolkitError("output_write", "Insufficient disk space for video output", 1)
        raise ToolkitError("invalid_input", "FFmpeg could not encode the requested video", 2)


async def _timeline(
    path: Path, *, first_only: bool = False
) -> tuple[list[int], Fraction, Fraction]:
    """Read source frame PTS, stream time base and container start."""
    await version_async("ffprobe")
    fields = "stream=time_base:frame=best_effort_timestamp:format=start_time"
    full = ["-select_streams", "V:0", "-show_entries", fields, "-of", "json", str(path)]
    # A short packet read normally reaches the first decoded frame for clip.
    intervals = [["-read_intervals", "%+#64"], []] if first_only else [[]]
    with _probe_errors():
        for interval in intervals:
            data = json.loads(await capture(*local_command("ffprobe", *interval, *full)))
            if frames := data.get("frames"):
                scale = Fraction(data["streams"][0]["time_base"])
                start = Fraction(data["format"].get("start_time", "0"))
                return [frame["best_effort_timestamp"] for frame in frames], scale, start
    raise ToolkitError("invalid_input", "Input has no video frames", 2)


def _microseconds(time: Fraction) -> int:
    return time.numerator * 1_000_000 // time.denominator


def _publish_clip(staged: Path, dest: Path) -> None:
    """Publish the complete MP4 only if the destination is still unused."""
    if os.name == "nt":
        os.rename(staged, dest)  # Windows rename refuses an existing destination.
        return
    try:
        os.link(staged, dest)
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS}:
            raise
        # On a volume without hard links, use the native exclusive rename if available.
        libc = ctypes.CDLL(None, use_errno=True)
        src, dst = os.fsencode(staged), os.fsencode(dest)
        if sys.platform == "linux" and hasattr(libc, "renameat2"):
            result = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
        elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
            result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
        else:
            raise
        if result != 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number), dest) from exc


async def clip(source: str | Path, start: float, end: float, output: str | Path) -> Path:
    """Write the half-open time range [start, end) in seconds as an MP4."""
    path = _source(source)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ToolkitError("invalid_input", "Expected finite times with 0 <= start < end", 2)
    dest = Path(output).expanduser().absolute()
    if dest == path or dest.is_dir():
        raise ToolkitError("invalid_input", "Choose an output file different from the input", 2)
    exists_message = f"Choose a new output file: found {dest.name!r}"
    if os.path.lexists(dest):
        raise ToolkitError("invalid_input", exists_message, 2)
    pts, tick, container_start = await _timeline(path, first_only=True)
    begin = pts[0] * tick + Fraction(str(start))
    stop = pts[0] * tick + Fraction(str(end))
    # Select source frames before shifting the output timeline to the requested start.
    options = [
        "-vf",
        f"trim=start_pts={math.ceil(begin / tick)}:end_pts={math.ceil(stop / tick)}",
        "-output_ts_offset",
        f"{-math.ceil(begin * 1_000_000)}us",
        "-f",
        "mp4",
    ]
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as staging:
            staged = Path(staging) / "clip.mp4"
            seek_us = max(0, _microseconds(begin - container_start))
            await _encode(path, seek_us, options, staged, copy_timestamps=True)
            with _probe_errors():
                _metadata(
                    await capture(*_probe_args(staged)),
                    empty_message="No video frames in the requested range",
                )
            try:
                _publish_clip(staged, dest)
            except FileExistsError as exc:
                raise ToolkitError("invalid_input", exists_message, 2) from exc
    except OSError as exc:
        raise ToolkitError("output_write", "Could not write the video clip", 1) from exc
    return dest


# Bound each pair of FFmpeg option strings even for long videos with very short chunks.
_CUTS_PER_BATCH = 2048


async def _encode_chunks(path: Path, seconds: float, staging: Path) -> ChunkOutput:
    pts, tick, container_start = await _timeline(path)
    times = [p * tick - container_start for p in pts]
    period = Fraction(str(seconds))
    origin = times[0]
    starts = []
    last_interval = -1
    for frame, timestamp in enumerate(times):
        interval = (timestamp - origin) // period
        if interval > last_interval:
            starts.append(frame)
            last_interval = interval

    for pos in range(0, len(starts), _CUTS_PER_BATCH):
        batch = starts[pos : pos + _CUTS_PER_BATCH]
        first = batch[0]
        seek = _microseconds(times[first])
        options = []
        if pos + len(batch) < len(starts):
            stop = times[starts[pos + len(batch)]]
            options += ["-t", f"{_microseconds(stop) - seek}us"]
        if len(batch) == 1:
            await _encode(path, seek, [*options, "-f", "mp4"], staging / f"chunk-{pos:08d}.mp4")
            continue
        # FFmpeg forces the first frame at or after each supplied time. Put the
        # threshold between frames so time-base rounding cannot miss the cut.
        # The segment muxer cuts at the planned source frame numbers.
        midpoints = ((times[i - 1] + times[i]) / 2 for i in batch[1:])
        keys = ",".join(f"{_microseconds(t) - seek}us" for t in midpoints)
        cuts = ",".join(str(i - first) for i in batch[1:])
        options += [
            "-force_key_frames",
            keys,
            "-f",
            "segment",
            "-segment_frames",
            cuts,
            "-segment_start_number",
            str(pos),
            "-reset_timestamps",
            "1",
            "-segment_format",
            "mp4",
        ]
        await _encode(path, seek, options, staging / "chunk-%08d.mp4")
    files = [staging / f"chunk-{i:08d}.mp4" for i in range(len(starts))]
    await _verify_chunks(staging, files, starts, len(times))
    return ChunkOutput(paths=files, start_timestamps=[float(times[i] - origin) for i in starts])


async def _verify_chunks(staging: Path, files: list[Path], starts: list[int], frames: int) -> None:
    mismatch = "Encoded chunks do not match the input timestamps"
    actual = sorted(staging.glob("chunk-*.mp4"))
    if actual != files:
        raise ToolkitError(
            "invalid_input", f"{mismatch}: expected {len(files)} parts, found {len(actual)}", 2
        )
    parts = zip(files, starts, [*starts[1:], frames], strict=True)

    async def verify_parts():
        for file, first, end in parts:
            command = local_command(
                "ffprobe",
                "-select_streams",
                "V:0",
                "-threads",
                "1",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(file),
            )
            try:
                count = int(await capture(*command))
            except (ValueError, subprocess.CalledProcessError) as exc:
                raise ToolkitError(
                    "invalid_input", f"{mismatch}: could not count frames in {file.name}", 2
                ) from exc
            if count != end - first:
                raise ToolkitError(
                    "invalid_input",
                    f"{mismatch}: {file.name} frame count is {count}, expected {end - first}",
                    2,
                )

    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    # A fixed set of workers consumes the shared iterator, even for thousands of parts.
    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(min(len(files), cpus, 8)):
                group.create_task(verify_parts())
    except ExceptionGroup as errors:
        # TaskGroup has stopped the siblings. Keep the failing part's CLI error and exit code.
        raise errors.exceptions[0] from None


async def chunk(source: str | Path, seconds: float, output_dir: str | Path) -> ChunkOutput:
    """Publish verified chunks and report where each starts on the source video clock."""
    path = _source(source)
    if not math.isfinite(seconds) or seconds < 0.000001:
        raise ToolkitError("invalid_input", "Chunk duration must be at least one microsecond", 2)
    dest = Path(output_dir).expanduser().absolute()
    created = False
    published = []
    try:
        try:
            dest.mkdir(parents=True)
            created = True
        except FileExistsError:
            if dest.is_symlink() or not dest.is_dir():
                raise ToolkitError(
                    "invalid_input", "Choose a new or empty output directory", 2
                ) from None
            entry = next(dest.iterdir(), None)
            if entry is not None:
                raise ToolkitError(
                    "invalid_input",
                    f"Choose a new or empty output directory: found {entry.name!r}",
                    2,
                ) from None
        with TemporaryDirectory(dir=dest, prefix=".cosmos-") as staging:
            stage = Path(staging)
            marker = stage / "link-test"
            marker.touch()
            try:
                os.link(marker, stage / "link-test-copy")
            except OSError as exc:
                raise ToolkitError(
                    "output_write", "Could not create a hard link in the chunk output directory", 1
                ) from exc
            chunks = await _encode_chunks(path, seconds, stage)
            for file in chunks.paths:
                output = dest / file.name
                os.link(file, output)
                published.append(output)
        return ChunkOutput(paths=published, start_timestamps=chunks.start_timestamps)
    except BaseException as exc:
        for output in published:
            output.unlink(missing_ok=True)
        if created:
            with suppress(OSError):
                dest.rmdir()
        if isinstance(exc, OSError):
            raise ToolkitError("output_write", "Could not publish video chunks", 1) from exc
        raise
