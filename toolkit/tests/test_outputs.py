# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import socket
import ssl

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


def mock_media(monkeypatch, serve):
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )


def job_context(runtime):
    job, _ = runtime.jobstore.create("generate.image2video", {})
    return Context(runtime, Execution(runtime.jobstore, job, Trace(runtime.home, job))), job


@pytest.mark.parametrize(
    "failure,code,exit_code,message",
    [
        (
            httpx.ConnectError,
            "media_unreachable",
            4,
            "Downloading the image from media.example failed",
        ),
        (httpx.ReadTimeout, "media_unreachable", 4, "from media.example timed out"),
        (httpx.RemoteProtocolError, "media_unreachable", 4, "from media.example failed"),
        (httpx.DecodingError, "invalid_input", 2, "could not be decoded"),
    ],
)
def test_failed_download_names_the_media_host(
    runtime, monkeypatch, failure, code, exit_code, message
):
    def serve(request):
        raise failure("refused", request=request)

    mock_media(monkeypatch, serve)
    with pytest.raises(ToolkitError) as exc:
        asyncio.run(source_file(job_context(runtime)[0], "https://media.example/a.png", "image"))
    assert (exc.value.code, exc.value.exit_code) == (code, exit_code)
    assert message in str(exc.value) and "endpoint" not in str(exc.value)


def every_attempt_failed(*errors):
    """The OSError anyio raises once every address of a host failed."""
    error = OSError("All connection attempts failed")
    error.__cause__ = ExceptionGroup("multiple connection attempts failed", list(errors))
    return error


REFUSED = ConnectionRefusedError(61, "Connect call failed ('127.0.0.1', 1)")


@pytest.mark.parametrize(
    "failure,cause,message",
    [
        (
            httpx.ConnectError,
            socket.gaierror(8, "nodename nor servname provided, or not known"),
            "failed (could not resolve the host)",
        ),
        (httpx.ConnectError, REFUSED, "failed (connection refused)"),
        (httpx.ConnectError, every_attempt_failed(REFUSED), "failed (connection refused)"),
        (
            httpx.ConnectError,
            ssl.SSLCertVerificationError(1, "certificate verify failed"),
            "failed (TLS error)",
        ),
        (httpx.ConnectError, OSError(65, "No route to host"), "failed"),
        (httpx.ConnectTimeout, TimeoutError(), "timed out"),
    ],
)
def test_failed_download_names_the_cause(runtime, monkeypatch, failure, cause, message):
    def serve(request):
        try:
            raise cause
        except OSError:  # as httpcore's connection pool re-raises it
            raise failure(str(cause), request=request) from None

    mock_media(monkeypatch, serve)
    with pytest.raises(ToolkitError) as exc:
        asyncio.run(source_file(job_context(runtime)[0], "https://media.example/a.png", "image"))
    assert (exc.value.code, exc.value.exit_code) == ("media_unreachable", 4)
    assert str(exc.value) == f"Downloading the image from media.example {message}"


@pytest.mark.parametrize(
    "variable,no_proxy,route",
    [
        ("HTTPS_PROXY", "", " through the configured proxy"),
        ("ALL_PROXY", "", " through the configured proxy"),
        ("HTTPS_PROXY", "media.example", ""),
        ("HTTP_PROXY", "", ""),
    ],
)
def test_failed_download_mentions_the_proxy_it_used(
    runtime, monkeypatch, variable, no_proxy, route
):
    def serve(request):
        raise httpx.ConnectError("refused", request=request) from REFUSED

    mock_media(monkeypatch, serve)
    monkeypatch.setenv(variable, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", no_proxy)
    with pytest.raises(ToolkitError) as exc:
        asyncio.run(source_file(job_context(runtime)[0], "https://media.example/a.png", "image"))
    expected = f"Downloading the image from media.example{route} failed (connection refused)"
    assert str(exc.value) == expected


@pytest.mark.parametrize(
    "location,message",
    [
        ("/loop", "redirects too many times"),
        ("ftp://media.example/a.png", r"off HTTP\(S\)"),
        ("https://media.example:abc/a.png", "redirects to an invalid URL"),
        ("https://media.example:99999/a.png", "invalid port"),
    ],
)
def test_bad_redirect_is_an_input_error(runtime, monkeypatch, location, message):
    def serve(request):
        if request.url.scheme != "https":  # as httpx's own transport refuses it
            raise httpx.UnsupportedProtocol(
                "Request URL has an unsupported protocol", request=request
            )
        return httpx.Response(302, headers={"Location": location})

    mock_media(monkeypatch, serve)
    with pytest.raises(ToolkitError, match=message) as exc:
        asyncio.run(source_file(job_context(runtime)[0], "https://media.example/loop", "image"))
    assert (exc.value.code, exc.value.exit_code) == ("invalid_input", 2)


@pytest.mark.parametrize(
    "status,mime,message",
    [
        (404, "text/html", r"\(HTTP 404\)"),
        (200, "text/html", r"\(got text/html\)"),
        (200, "", r"\(got no type\)"),
    ],
)
def test_rejected_download_says_why(runtime, monkeypatch, status, mime, message):
    headers = {"Content-Type": mime} if mime else {}
    mock_media(monkeypatch, lambda request: httpx.Response(status, content=b"x", headers=headers))
    with pytest.raises(ToolkitError, match=message) as exc:
        asyncio.run(source_file(job_context(runtime)[0], "https://media.example/a.png", "image"))
    assert (exc.value.code, exc.value.exit_code) == ("invalid_input", 2)


@pytest.mark.parametrize("declared", [True, False])
def test_download_stops_past_its_limit(runtime, monkeypatch, declared):
    sent = []

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                sent.append(1)
                yield bytes(65536)

    def serve(request):
        headers = {"Content-Type": "image/png"}
        if declared:
            headers["Content-Length"] = "10000000"
        return httpx.Response(200, headers=headers, stream=Endless())

    mock_media(monkeypatch, serve)
    ctx, job = job_context(runtime)
    with pytest.raises(ToolkitError, match="Input image exceeds 100,000 bytes") as exc:
        asyncio.run(source_file(ctx, "https://media.example/a.png", "image", limit=100_000))
    assert (exc.value.code, exc.value.exit_code) == ("invalid_input", 2)
    # Refused on its Content-Length before any byte, or within one chunk past the limit.
    assert len(sent) <= (1 if declared else 3)
    folder = runtime.home / "media" / job.job_id
    assert not folder.exists() or not any(folder.iterdir())


def test_download_within_its_limit(runtime, monkeypatch):
    mock_media(
        monkeypatch,
        lambda request: httpx.Response(
            200, content=b"p" * 5000, headers={"Content-Type": "image/png"}
        ),
    )
    path = asyncio.run(
        source_file(job_context(runtime)[0], "https://media.example/a.png", "image", limit=5000)
    )
    assert path.read_bytes() == b"p" * 5000
