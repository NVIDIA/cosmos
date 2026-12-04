# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json
from pathlib import Path

import httpx
import pytest

MP4 = b"\0\0\0\x18ftypisom" + bytes(12)
PNG = b"\x89PNG\r\n\x1a\n" + bytes(12)


def b64(data):
    return base64.b64encode(data).decode("ascii")


@pytest.fixture
def native(monkeypatch, invoke):
    client = httpx.AsyncClient
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "https://generator.test/v1/infer")
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "nim")
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "test-key")
    monkeypatch.delenv("COSMOS_GENERATE_MODEL", raising=False)

    def call(handler, *args):
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
        )
        return invoke("generate", *args)

    return call


@pytest.mark.parametrize(
    "case", ["i2v-url", "text", "v2v-reference", "edge", "blur", "wsm", "edit"]
)
def test_native_contract(case, native, tmp_path):
    endpoint = "https://generator.test/v1/infer"
    url = "https://media.test/video.mp4"
    video = tmp_path / "in.mp4"
    video.write_bytes(MP4)
    image = tmp_path / "in.png"
    image.write_bytes(PNG)
    expected = {"prompt": "move", "seed": 7, "num_inference_steps": 8}
    video_ref = "data:video/mp4;base64," + b64(MP4)
    image_ref = "data:image/png;base64," + b64(PNG)
    get_calls, posts = [], []
    args = ["--prompt", "move", "--seed", "7", "--num-inference-steps", "8"]
    if case == "edit":
        args = ["image-edit", "--image", str(image), "--size", "1024x1024", *args]
        expected = {
            "prompt": "move",
            "seed": 7,
            "steps": 8,
            "image": image_ref,
            "resize_response_image": False,
            "width": 1024,
            "height": 1024,
        }
    else:
        args += ["--fps", "24", "--num-frames", "25", "--size", "320x192"]
        expected.update(fps=24, num_frames=25, resolution="256_16_9")
        if case == "i2v-url":
            args = ["image2video", "--image", "https://media.test/scene.png", *args]
            expected.update(model_mode="image2video", input_reference=image_ref)
        elif case == "text":
            args = ["predict", *args]
            expected["model_mode"] = "text2video"
        elif case == "v2v-reference":
            args = ["predict", "--video", url, "--video-url-mode", "reference", *args]
            expected.update(model_mode="video2video", input_reference=url)
        else:
            args = [
                "transfer",
                "--video",
                str(video),
                "--resolution",
                "256",
                "--control",
                case,
                *args,
            ]
            control = True
            if case == "wsm":
                control_path = tmp_path / "map.mp4"
                control_path.write_bytes(MP4 + b"map")
                args += ["--control-video", str(control_path)]
                control = {"video": "data:video/mp4;base64," + b64(control_path.read_bytes())}
            expected.update(
                model_mode="video2video", input_reference=video_ref, transfer={case: control}
            )

    def serve(request):
        if request.method == "GET":
            assert "authorization" not in request.headers
            get_calls.append(str(request.url))
            return httpx.Response(200, headers={"content-type": "image/png"}, content=PNG)
        assert request.method == "POST" and str(request.url) == endpoint
        assert request.headers["authorization"] == "Bearer test-key"
        posts.append(json.loads(request.content))
        body = (
            {"artifacts": [{"base64": b64(PNG), "seed": 42, "finishReason": "SUCCESS"}]}
            if case == "edit"
            else {"b64_video": b64(MP4), "action": None}
        )
        return httpx.Response(200, headers={"x-request-id": "native-1"}, json=body)

    reply = native(serve, *args)
    assert reply.exit_code == 0, reply.output
    assert posts == [expected]
    assert get_calls == (["https://media.test/scene.png"] if case == "i2v-url" else [])
    result = json.loads(reply.stdout)["result"]
    assert result["request_id"] == "native-1" and result["model"] is None
    assert Path(result["path"]).read_bytes() == (PNG if case == "edit" else MP4)
    assert result["effective"]["seed"] == (42 if case == "edit" else None)
    assert "fps" in result["effective"]["not_reported"]


@pytest.mark.parametrize(
    ("status", "body", "exit_code"),
    [
        (503, {}, 7),
        (422, {}, 6),
        (202, {}, 6),
        (200, {}, 6),
        (200, {"b64_video": "!"}, 6),
        (200, {"b64_video": b64(PNG)}, 6),
    ],
)
def test_native_failure_preserves_output(native, tmp_path, status, body, exit_code):
    output = tmp_path / "out.mp4"
    output.write_bytes(b"previous")
    reply = native(
        lambda r: httpx.Response(status, json=body),
        "predict",
        "--prompt",
        "go",
        "--output",
        str(output),
    )
    assert reply.exit_code == exit_code
    assert output.read_bytes() == b"previous"


def test_reject_nim_errors_before_dispatch(native, tmp_path):
    orig = tmp_path / "in.mp4"
    orig.write_bytes(MP4)

    def forbidden(request):
        pytest.fail("Should not contact endpoint")

    for args in (["--size", "100x200"], ["--video", str(orig), "--output", str(orig)]):
        assert native(forbidden, "predict", "--prompt", "go", *args).exit_code == 2
    assert orig.read_bytes() == MP4


def test_native_rejection_preserves_field_error(native):
    def reject(req):
        return httpx.Response(
            422, json={"error": {"message": "Transfer needs 25 frames, got 17. test-key"}}
        )

    response = native(reject, "predict", "--prompt", "test")
    assert response.exit_code == 6 and "test-key" not in response.stdout
    assert json.loads(response.stdout)["error"]["details"] == {
        "status": 422,
        "message": "Transfer needs 25 frames, got 17. [REDACTED]",
    }
