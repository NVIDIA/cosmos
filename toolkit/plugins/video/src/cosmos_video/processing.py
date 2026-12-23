# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local video operations backed by the system FFmpeg installation."""

import asyncio
import json
import math
import os
import subprocess
from contextlib import contextmanager, suppress
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field

from cosmos_toolkit import Empty, ToolkitError

from .sampling import capture, communicate, frame_timestamps, local_command, version_async


class VideoInfo(Empty):
    codec: str
    width: int
    height: int
    rotation: int = Field(description="Counterclockwise display rotation in degrees modulo 360")
    fps: float | None
    duration: float | None


class ClipOutput(Empty):
    path: Path
    mime: Literal["video/mp4"] = "video/mp4"
    bytes: int


class ChunkOutput(Empty):
    paths: list[Path]
    files: list[ClipOutput] = Field(description="MP4 metadata in the same order as paths")
    start_timestamps: list[float] = Field(
        description="Seconds from the first source video frame to each part, in the order of paths"
    )


def _local_path(value: str | Path) -> Path:
    try:
        return Path(value).expanduser().absolute()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolkitError("invalid_input", "Invalid local video path", 2) from exc


def _source(source: str | Path) -> Path:
    try:
        path = _local_path(source).resolve()
        if path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise ToolkitError("invalid_input", "Expected a local video file", 2)


def _probe_args(source):
    return local_command(
        "ffprobe",
        "-select_streams",
        "V:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,duration,nb_read_frames:stream_side_data_list",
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


class Inspection(VideoInfo):
    frames: int


async def inspect_video(source: str | Path) -> Inspection:
    """Count decoded frames, including on streams without a reliable duration or frame count."""
    args = _probe_args(source)
    await version_async("ffprobe")
    with _probe_errors():
        raw = await capture(*args[:-1], "-count_frames", args[-1])
        info = _metadata(raw)
        count = int(json.loads(raw)["streams"][0]["nb_read_frames"])
        return Inspection(**info.model_dump(), frames=count)


def _metadata(output, *, empty_message="Input has no video stream"):
    data = json.loads(output)
    if not data["streams"]:
        raise ToolkitError("invalid_input", empty_message, 2)
    video = data["streams"][0]
    rate = video.get("avg_frame_rate", "0/0")
    duration = video.get("duration")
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
                # Clip uses only the time origin. Later discontinuities matter
                # when sampling or splitting the whole recording.
                return frame_timestamps(frames[:1] if first_only else frames), scale, start
    raise ToolkitError("invalid_input", "Input has no video frames", 2)


def _microseconds(time: Fraction) -> int:
    return time.numerator * 1_000_000 // time.denominator


async def clip(source: str | Path, start: float, end: float, output: str | Path) -> ClipOutput:
    """Write the half-open time range [start, end) in seconds as an MP4."""
    path = _source(source)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ToolkitError("invalid_input", "Expected finite times with 0 <= start < end", 2)
    dest = _local_path(output)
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
            result = ClipOutput(path=dest, bytes=staged.stat().st_size)
            try:
                os.link(staged, dest)
            except FileExistsError as exc:
                raise ToolkitError("invalid_input", exists_message, 2) from exc
    except OSError as exc:
        raise ToolkitError(
            "output_write", "Could not write the clip. Check hard link support and free space", 1
        ) from exc
    return result


# Bound each pair of FFmpeg option strings even for long videos with very short chunks.
_CUTS_PER_BATCH = 2048


async def _encode_chunks(
    path: Path, seconds: float, staging: Path
) -> tuple[list[Path], list[float]]:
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
    return files, [float(times[i] - origin) for i in starts]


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
    dest = _local_path(output_dir)
    created = False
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
            staged, starts = await _encode_chunks(path, seconds, stage)
            paths = [dest / file.name for file in staged]
            files = [
                ClipOutput(path=target, bytes=file.stat().st_size)
                for file, target in zip(staged, paths, strict=True)
            ]
            result = ChunkOutput(paths=paths, files=files, start_timestamps=starts)
            # Ownership can change between checking and deleting a published path.
            # Leave completed parts in place and report which links succeeded.
            for index, (file, target) in enumerate(zip(staged, paths, strict=True)):
                try:
                    os.link(file, target)
                except OSError as exc:
                    raise ToolkitError(
                        "output_write",
                        "Could not publish video chunks",
                        details={"published_paths": [str(p) for p in paths[:index]]},
                    ) from exc
        return result
    except BaseException as exc:
        if created:
            with suppress(OSError):
                dest.rmdir()
        if isinstance(exc, OSError):
            raise ToolkitError("output_write", "Could not publish video chunks", 1) from exc
        raise
