# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio

import httpx
import pytest

from cosmos_toolkit.contracts import Context, ToolkitError
from cosmos_toolkit.execution import Execution
from cosmos_toolkit.outputs import save_media, source_file
from cosmos_toolkit.tracing import Trace


async def parts(*values):
    for value in values:
        yield value


METADATA = {"model": "model", "request_id": "r", "mime": "video/mp4"}


def save(ctx, data, output=None):
    return asyncio.run(save_media(ctx, data, name="video.mp4", output=output, **METADATA))


@pytest.mark.parametrize("location", ["default", "shared", "explicit"])
def test_output_locations(runtime, tmp_path, location):
    job, _ = runtime.jobstore.create("generate.image2video", {})
    ctx = Context(runtime, Execution(runtime.jobstore, job, Trace(runtime.home, job)))
    shared = tmp_path / "workspace"
    if location != "default":
        config = runtime.config()
        config.media.dir = shared
        runtime.save(config)
    output = tmp_path / "chosen.mp4" if location == "explicit" else None
    result = save(ctx, parts(b"first", b"second"), output)
    root = shared if location == "shared" else runtime.home / "media"
    path = output or root / job.job_id / "video.mp4"
    assert result.model_dump() == {**METADATA, "path": str(path), "bytes": 11}
    assert path.read_bytes() == b"firstsecond"
    assert path.stat().st_mode & 0o777 == 0o600
    if output is None:
        assert path.parent.stat().st_mode & 0o777 == 0o700


def test_interrupted_or_empty_stream_preserves_destination(runtime, tmp_path):
    async def interrupted():
        yield b"incomplete"
        raise asyncio.CancelledError

    path = tmp_path / "workspace" / "previous.mp4"
    path.parent.mkdir()
    path.write_bytes(b"previous")
    with pytest.raises(asyncio.CancelledError):
        save(Context(runtime), interrupted(), path)
    with pytest.raises(ToolkitError, match="empty"):
        save(Context(runtime), parts(), path)
    assert path.read_bytes() == b"previous"
    assert list(path.parent.iterdir()) == [path]


def test_default_path_requires_runtime_job(runtime):
    with pytest.raises(ToolkitError, match="job ID"):
        save(Context(runtime), parts(b"media"))
    assert not (runtime.home / "media").exists()


@pytest.mark.parametrize(
    "kind,mime", [("image", "image/jpeg"), ("video", "application/octet-stream")]
)
def test_fetched_media_uses_job_folder(runtime, monkeypatch, kind, mime):
    job, _ = runtime.jobstore.create("generate.image2video", {})
    ctx = Context(runtime, Execution(runtime.jobstore, job, Trace(runtime.home, job)))

    content = b"pic" if kind == "image" else b"\0\0\0\x18ftypisom" + bytes(12)

    def serve(request):
        assert "authorization" not in request.headers
        return httpx.Response(200, content=content, headers={"Content-Type": mime})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    path = asyncio.run(source_file(ctx, "https://example.test/source", kind))
    assert path.parent == runtime.home / "media" / job.job_id
    assert path.read_bytes() == content
    assert path.suffix in ({".jpg", ".jpeg"} if kind == "image" else {".mp4"})
    assert asyncio.run(source_file(ctx, str(path), kind)) == path


def test_url_rejected_by_http_client_is_an_input_error(runtime):
    url = "https://media.example/" + "x" * 70_000
    with pytest.raises(ToolkitError) as exc:
        asyncio.run(source_file(Context(runtime), url, "video"))
    assert (exc.value.code, exc.value.exit_code) == ("invalid_input", 2)
