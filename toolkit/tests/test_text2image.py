# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json

import httpx
import pytest

PNG = b"\x89PNG\r\n\x1a\n" + bytes(12)
JPEG = b"\xff\xd8\xff\xe0" + bytes(12)


def b64(data):
    return base64.b64encode(data).decode("ascii")


@pytest.fixture
def t2i_cli(invoke, monkeypatch, tmp_path):
    output = tmp_path / "image.out"
    output.write_bytes(b"previous")
    client = httpx.AsyncClient
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "test-image-key")
    monkeypatch.delenv("COSMOS_GENERATE_MODEL", raising=False)

    def call(handler, *extra, action="text2image"):
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
        )
        return invoke("generate", action, "--prompt", "robot", "--output", str(output), *extra)

    return call, output


def forbidden(request):
    pytest.fail("No request expected")


@pytest.mark.parametrize(
    ("backend", "limit"),
    [(None, None), ("openai.images.generations", "4096"), ("trtllm.images.generations", None)],
)
def test_openai_image_generations(t2i_cli, backend, limit):
    call, output = t2i_cli
    bodies = []

    def serve(request):
        assert str(request.url) == "https://model.example/v1/images/generations"
        assert request.headers["Authorization"] == "Bearer test-image-key"
        bodies.append(json.loads(request.content))
        item = {"b64_json": b64(PNG), "revised_prompt": "a robot"}
        return httpx.Response(
            200, json={"data": [item], "model": "served"}, headers={"x-request-id": "r1"}
        )

    extra = ["--backend", backend] if backend else []
    extra += ["--max-sequence-length", limit] if limit else []
    trtllm = backend == "trtllm.images.generations"
    extra += [] if trtllm else ["--flow-shift", "10"]
    reply = call(
        serve,
        *extra,
        "--endpoint",
        "https://model.example/v1/images/generations",
        "--model",
        "edge",
        "--size",
        "832x480",
        "--seed",
        "0",
        "--num-inference-steps",
        "35",
        "--guidance-scale",
        "6",
        "--negative-prompt",
        "blurry",
    )
    assert reply.exit_code == 0, reply.output
    expected = {
        "prompt": "robot",
        "size": "832x480",
        "seed": 0,
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "negative_prompt": "blurry",
        "model": "edge",
        "response_format": "b64_json",
        "n": 1,
    }
    if limit:
        expected["max_sequence_length"] = int(limit)
    if not trtllm:
        expected["flow_shift"] = 10.0
    if backend == "trtllm.images.generations":
        expected |= {
            "format": "png",
            "max_sequence_length": 4096,
            "extra_params": {
                "use_resolution_template": False,
                "use_duration_template": False,
                "use_system_prompt": False,
                "enable_audio": False,
                "output_type": "image",
            },
        }
    assert bodies == [expected]
    media = json.loads(reply.stdout)["result"]
    assert media["mime"] == "image/png" and output.read_bytes() == PNG
    assert media["request_id"] == "r1" and media["model"] == "served"
    assert media["effective"]["expanded_prompt"] == "a robot"


def test_trtllm_rejects_flow_shift(t2i_cli):
    call, output = t2i_cli
    endpoint = ["--endpoint", "https://model.example/v1/images/generations", "--model", "edge"]
    backend = ["--backend", "trtllm.images.generations"]
    reply = call(forbidden, *backend, *endpoint, "--flow-shift", "3")
    assert reply.exit_code == 2, reply.output
    assert "--flow-shift" in json.loads(reply.stdout)["error"]["message"]
    assert output.read_bytes() == b"previous"


def test_nim_text2image(t2i_cli):
    call, output = t2i_cli
    bodies = []

    def serve(request):
        assert str(request.url) == "https://generator.test/v1/infer"
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, json={"b64_image": b64(JPEG), "id": "body-id"}, headers={"x-request-id": "r2"}
        )

    reply = call(
        serve,
        "--backend",
        "nim",
        "--endpoint",
        "https://generator.test/v1/infer",
        "--size",
        "960x960",
        "--seed",
        "7",
        "--guidance-scale",
        "4",
    )
    assert reply.exit_code == 0, reply.output
    assert bodies == [
        {
            "prompt": "robot",
            "seed": 7,
            "guidance_scale": 4.0,
            "model_mode": "text2image",
            "num_frames": 1,
            "resolution": "720_1_1",
        }
    ]
    media = json.loads(reply.stdout)["result"]
    assert media["mime"] == "image/jpeg" and output.read_bytes() == JPEG
    assert media["request_id"] == "r2"


@pytest.mark.parametrize(
    ("action", "backend", "message"),
    [
        ("text2image", "openai.video.sync", "requires an image generation backend"),
        ("text2image", "openai.video.async", "requires an image generation backend"),
        ("text2image", "openai.images.edits", "requires an image generation backend"),
        ("image2video", "openai.images.generations", "require a video backend"),
        ("predict", "trtllm.images.generations", "require a video backend"),
    ],
)
def test_backend_guards(t2i_cli, tmp_path, action, backend, message):
    call, output = t2i_cli
    extra = ["--endpoint", "https://model.example/v1/x", "--model", "m", "--backend", backend]
    if action == "image2video":
        image = tmp_path / "in.png"
        image.write_bytes(PNG)
        extra += ["--image", str(image)]
    reply = call(forbidden, *extra, action=action)
    assert reply.exit_code == 2, reply.output
    assert message in json.loads(reply.stdout)["error"]["message"]
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize(
    ("size", "sent"), [("256_1_1", "256x256"), ("480", "832x480"), ("1024x1024", "1024x1024")]
)
def test_openai_size_tiers(t2i_cli, size, sent):
    call, _ = t2i_cli
    sizes = []

    def serve(request):
        sizes.append(json.loads(request.content)["size"])
        return httpx.Response(200, json={"data": [{"b64_json": b64(PNG)}]})

    extra = ["--endpoint", "https://model.example/v1", "--model", "edge", "--size", size]
    reply = call(serve, *extra)
    assert reply.exit_code == 0, reply.output
    assert sizes == [sent]


@pytest.mark.server_record  # refused before the job's metadata requests too
@pytest.mark.parametrize("size", ["720_16_10", ""])
def test_openai_unsupported_size(t2i_cli, size):
    call, output = t2i_cli
    extra = ["--endpoint", "https://model.example/v1", "--model", "edge", "--size", size]
    reply = call(forbidden, *extra)
    assert reply.exit_code == 2, reply.output
    assert f"Unsupported size: {size}" in json.loads(reply.stdout)["error"]["message"]
    assert output.read_bytes() == b"previous"


@pytest.mark.server_record
@pytest.mark.parametrize("size", ["1x1", ""])
def test_nim_unsupported_size(t2i_cli, size):
    call, output = t2i_cli
    extra = ["--backend", "nim", "--endpoint", "https://generator.test/v1/infer", "--size", size]
    reply = call(forbidden, *extra)
    assert reply.exit_code == 2, reply.output
    message = json.loads(reply.stdout)["error"]["message"]
    assert f"Unsupported Cosmos3 NIM resolution: {size}" in message
    assert output.read_bytes() == b"previous"


@pytest.mark.server_record
def test_nim_refuses_max_sequence_length(t2i_cli):
    call, output = t2i_cli
    extra = ["--backend", "nim", "--endpoint", "https://generator.test/v1/infer"]
    reply = call(forbidden, *extra, "--max-sequence-length", "128")
    assert reply.exit_code == 2, reply.output
    assert "--max-sequence-length" in json.loads(reply.stdout)["error"]["message"]
    assert output.read_bytes() == b"previous"


def test_video_reply_names_trtllm_backend(t2i_cli):
    call, output = t2i_cli
    mp4 = bytes(4) + b"ftypisom" + bytes(8)

    def serve(request):
        return httpx.Response(200, json={"data": [{"b64_json": b64(mp4)}]})

    extra = ["--endpoint", "https://model.example/v1/images/generations", "--model", "m"]
    reply = call(serve, *extra)
    assert reply.exit_code == 6, reply.output
    assert "trtllm.images.generations" in json.loads(reply.stdout)["error"]["message"]
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("backend", ["openai.images.generations", "nim"])
def test_invalid_image_artifact(t2i_cli, backend):
    call, output = t2i_cli

    def serve(request):
        if backend == "nim":
            return httpx.Response(200, json={"b64_video": b64(b"not an image")})
        return httpx.Response(200, json={"data": [{"b64_json": b64(b"not an image")}]})

    extra = ["--backend", backend, "--endpoint", "https://model.example/v1/x"]
    if backend != "nim":
        extra += ["--model", "m"]
    reply = call(serve, *extra)
    assert reply.exit_code == 6, reply.output
    result = json.loads(reply.stdout)
    assert result["job"]["status"] == "failed" and result["error"]["code"] == "backend_error"
    assert output.read_bytes() == b"previous"
