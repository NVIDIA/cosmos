# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import json
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import execution


@pytest.mark.parametrize("remote", [False, True])
def test_image2video(invoke, monkeypatch, runtime, tmp_path, remote):
    image = tmp_path / "original.png"
    image.write_bytes(b"source-image")
    source = "https://media.example/photo.png" if remote else str(image)
    video = b"\x00\x00\x00\x18ftypisom" + bytes(20)

    def serve(req):
        if req.method == "GET":
            assert req.url.host == "media.example" and "authorization" not in req.headers
            return httpx.Response(
                200, content=image.read_bytes(), headers={"Content-Type": "image/png"}
            )
        assert req.headers["Authorization"] == "Bearer generate-test-key"
        assert req.url.path == "/v1/videos/sync"
        assert b'name="input_reference"' in req.content and image.read_bytes() in req.content
        assert b'name="fps"\r\n\r\n8' in req.content
        headers = {"Content-Type": "video/mp4", "x-request-id": "r1"}
        return httpx.Response(200, content=video, headers=headers)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "nano")
    from cosmos_toolkit.runtime import Config

    monkeypatch.setenv("MODEL_TOKEN", "generate-test-key")
    # A key in config.yaml goes only to the endpoint bound beside it.
    binding = {"endpoint": "https://model.example/v1/videos/sync"}
    runtime.save(Config(settings={"generate": binding | {"api_key": {"env": "MODEL_TOKEN"}}}))
    flags = ["generate", "image2video", "--image", source, "--prompt", "animate"]
    assert invoke(*flags, "--fps", "6.25").exit_code == 2
    assert not runtime.jobstore.list()
    reply = invoke(*flags, "--fps", "8")
    assert reply.exit_code == 0, reply.output
    assert "generate-test-key" not in reply.stdout
    data = json.loads(reply.stdout)
    media = data["result"]
    assert Path(media["path"]) == runtime.home / "media" / data["job"]["job_id"] / "video.mp4"
    assert Path(media["path"]).read_bytes() == video and media["request_id"] == "r1"
    assert media["model"] is None
    assert media["effective"]["fps"] is None and "fps" in media["effective"]["not_reported"]


def mock_video_endpoint(monkeypatch, serve):
    client = httpx.AsyncClient
    transport = httpx.MockTransport(serve)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "test")
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "https://model.example/v1/videos/sync")


def test_predict_retry_reuses_job_with_main_action_signature(invoke, monkeypatch, runtime):
    # Predict's action signature on main before progressive discovery (c452cd9).
    legacy_signature = "8ee8cd250db46d4b6821e9f92be341c8f7c606a79b91693226512a98b9221c83"
    requests = []

    def serve(request):
        requests.append(request)
        return httpx.Response(
            200, content=b"\0\0\0\x18ftypisom", headers={"Content-Type": "video/mp4"}
        )

    mock_video_endpoint(monkeypatch, serve)
    command = ("generate", "predict", "--idempotency-key", "original")
    with monkeypatch.context() as legacy:
        legacy.setattr(execution, "action_signature", lambda action: legacy_signature)
        first = invoke(*command, "--prompt", "tilt")
    assert first.exit_code == 0, first.output

    retry = invoke(*command, "--prompt", "tilt")
    assert retry.exit_code == 0, retry.output
    original, repeated = (json.loads(response.stdout) for response in (first, retry))
    assert repeated["job"]["job_id"] == original["job"]["job_id"]
    assert repeated["result"] == original["result"]

    for changes in (
        ("--prompt", "pan"),
        ("--prompt", "tilt", "--endpoint", "https://other.example/v1/videos/sync"),
    ):
        rejected = invoke(*command, *changes)
        assert rejected.exit_code == 2, rejected.output
        assert "Idempotency key has different input/settings" in rejected.output
    assert len(requests) == len(runtime.jobstore.list()) == 1


@pytest.mark.parametrize("action", ["text", "predict", "edge", "blur", "wsm"])
@pytest.mark.parametrize("reference", [True, False])
def test_video_actions(invoke, tmp_path, monkeypatch, action, reference):
    from email import policy
    from email.parser import BytesParser

    url = "https://media.example/scene.mp4?clip=1&start=0"
    control = action if action in {"edge", "blur", "wsm"} else None
    command = "transfer" if control else "predict"
    args = ["generate", command, "--prompt", "tilt", "--num-frames", "17"]
    expected = {"model": b"test", "prompt": b"tilt", "num_frames": b"17"}

    source = tmp_path / "scene.mp4"
    source.write_bytes(b"scene")
    if action != "text" and reference:
        args += ["--video", url]
        expected["video_reference"] = json.dumps({"video_url": url}).encode()
    elif action != "text":
        args += ["--video", str(source)]
        expected["input_reference"] = b"scene"
    if control:
        args += ["--control", control, "--resolution", "256"]
        options = {"resolution": "256"}
        if control == "wsm":
            assert invoke(*args).exit_code == 2
            control_file = tmp_path / "control.mp4"
            control_file.write_bytes(b"control")
            args += ["--control-video", str(control_file)]
            expected.update(control_reference=b"control", control_type=b"wsm")
        else:
            options[control] = True
        expected["extra_params"] = json.dumps(options).encode()

    def serve(req):
        assert req.method == "POST" and req.url.host == "model.example"
        header = f"Content-Type: {req.headers['content-type']}\r\n\r\n".encode()
        parts = BytesParser(policy=policy.default).parsebytes(header + req.content)
        data = {
            p.get_param("name", header="Content-Disposition"): p.get_payload(decode=True)
            for p in parts.iter_parts()
        }
        assert data == expected
        headers = {"Content-Type": "video/mp4"}
        return httpx.Response(200, content=b"\0\0\0\x18ftypisom", headers=headers)

    mock_video_endpoint(monkeypatch, serve)
    reply = invoke(*args, "--video-url-mode", "reference")
    assert reply.exit_code == 0, reply.output


@pytest.mark.parametrize("command", ["predict", "transfer"])
def test_guidance_flow_shift_and_extra_params(invoke, tmp_path, monkeypatch, command):
    source = tmp_path / "scene.mp4"
    source.write_bytes(b"scene")
    args = ["generate", command, "--prompt", "tilt", "--video", str(source)]
    args += ["--guidance-scale", "6", "--flow-shift", "10"]
    extra = {"guardrails": False, "edge": {"control_path": "control_edge.mp4"}}
    sent = []

    def serve(req):
        sent.append(req.content)
        return httpx.Response(
            200, content=b"\0\0\0\x18ftypisom", headers={"Content-Type": "video/mp4"}
        )

    mock_video_endpoint(monkeypatch, serve)
    for invalid in ("[1]", '{"x": NaN}'):
        assert invoke(*args, "--extra-params", invalid).exit_code == 2
    assert not sent
    reply = invoke(*args, "--extra-params", json.dumps(extra))
    assert reply.exit_code == 0, reply.output
    # Transfer's own options come first; the caller's entries replace them.
    expected = {"resolution": "720", "edge": True} | extra if command == "transfer" else extra
    form = {"guidance_scale": "6.0", "flow_shift": "10.0", "extra_params": json.dumps(expected)}
    for name, value in form.items():
        assert f'name="{name}"\r\n\r\n{value}\r\n'.encode() in sent[0]


@pytest.mark.parametrize(
    ("size", "sent"),
    [
        ("256", b"320x192"),
        ("720", b"1280x720"),
        ("480_3_4", b"544x736"),
        ("336x256", b"336x256"),
        ("big", None),
        ("256_2_1", None),
        ("0x192", None),
        ("", None),
    ],
)
def test_video_size_tiers(invoke, monkeypatch, size, sent):
    from email import policy
    from email.parser import BytesParser

    # A tier or tier key becomes its pixels; any other text is refused before sending.
    seen, sizes = [], []

    def serve(req):
        seen.append(req.url.path)
        header = f"Content-Type: {req.headers['content-type']}\r\n\r\n".encode()
        parts = BytesParser(policy=policy.default).parsebytes(header + req.content)
        names = {p.get_param("name", header="Content-Disposition"): p for p in parts.iter_parts()}
        sizes.append(names["size"].get_payload(decode=True))
        return httpx.Response(
            200, content=b"\0\0\0\x18ftypisom", headers={"Content-Type": "video/mp4"}
        )

    mock_video_endpoint(monkeypatch, serve)
    reply = invoke("generate", "predict", "--prompt", "roll", "--size", size)
    if sent is None:
        assert reply.exit_code == 2, reply.output
        assert f"Unsupported size: {size}" in json.loads(reply.stdout)["error"]["message"]
        assert not seen
    else:
        assert reply.exit_code == 0, reply.output
        assert sizes == [sent]


def test_size_help_names_the_tiers(invoke):
    reply = invoke("generate", "predict", "--help")
    assert reply.exit_code == 0, reply.output
    assert "WIDTHxHEIGHT, or a Cosmos3 tier" in " ".join(reply.output.split())


@pytest.mark.parametrize("action", ["predict", "transfer"])
@pytest.mark.parametrize("mime", ["application/octet-stream", None, "video/mp4", "text/html"])
@pytest.mark.parametrize("valid", [True, False])
def test_video_url_upload(invoke, monkeypatch, runtime, action, mime, valid):
    fixture = Path(__file__).resolve().parents[2] / "assets/demos/mp4/physics_newton_cradle.mp4"
    content = fixture.read_bytes() if valid else b"<html>Media unavailable</html>"
    calls = []

    async def fragments():
        yield content[:5]
        yield content[5:]

    def serve(request):
        calls.append(request.method)
        if request.method == "GET":
            assert "authorization" not in request.headers
            headers = {"Content-Type": mime} if mime else {}
            return httpx.Response(200, content=fragments(), headers=headers)
        assert content in request.content
        return httpx.Response(200, content=content, headers={"Content-Type": "video/mp4"})

    mock_video_endpoint(monkeypatch, serve)
    url = "https://media.example/source?id=1"
    reply = invoke("generate", action, "--video", url, "--prompt", "tilt")
    if valid and mime != "text/html":
        assert reply.exit_code == 0, reply.output
        assert calls == ["GET", "POST"]
        assert Path(json.loads(reply.stdout)["result"]["path"]).read_bytes() == content
    else:
        assert calls == ["GET"] and reply.exit_code == 2
        assert json.loads(reply.stdout)["error"]["code"] == "invalid_input"
        assert not any(p.is_file() for p in (runtime.home / "media").rglob("*"))


def test_generator_rejection_reaches_cli_and_job(invoke, monkeypatch, tmp_path, runtime):
    from cosmos_toolkit.runtime import Config

    image = tmp_path / "input.jpg"
    image.write_bytes(b"input")
    key = "private-test-value"
    key_file = tmp_path / "credential"
    key_file.write_text(key)
    runtime.save(
        Config(
            settings={
                "generate": {
                    "model": "nano",
                    "endpoint": "https://model.test/v1/videos/sync",
                    "api_key": {"file": str(key_file)},
                }
            }
        )
    )
    client = httpx.AsyncClient

    def reject(req):
        assert req.headers["Authorization"] == "Bearer " + key
        if req.url.path == "/v1/models":  # --check needs the model list
            return httpx.Response(200, json={"data": [{"id": "nano"}]})
        return httpx.Response(422, json={"detail": "num_frames must be 4k+1 " + key + "x" * 700})

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reject), **kw)
    )
    assert invoke("generate", "--check").exit_code == 0
    result = invoke("generate", "image2video", "--prompt", "test", "--image", str(image))
    assert result.exit_code == 6, result.output
    d = json.loads(result.stdout)
    details = d["error"]["details"]
    assert details["status"] == 422 and details["message"].startswith(
        "num_frames must be 4k+1 [REDACTED]"
    )
    assert len(details["message"]) == 512 and key not in result.stdout
    assert d["job"]["error"]["details"] == details
    key_file.unlink()
    assert invoke("generate", "--check").exit_code == 3
