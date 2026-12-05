# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import base64
import json
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def edit(invoke, monkeypatch, tmp_path):
    png = b"\x89PNG\r\n\x1a\n" + bytes(12)
    source = tmp_path / "input.png"
    source.write_bytes(png)
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "test-key")
    client = httpx.AsyncClient

    def call(serve, *extra):
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
        )
        return invoke(
            "generate",
            "image-edit",
            "--backend",
            "nim",
            "--endpoint",
            "https://image.test/v1/infer",
            "--image",
            str(source),
            "--prompt",
            "paint blue",
            *extra,
        )

    return call, png


@pytest.mark.parametrize("explicit_size", [True, False])
def test_native_edit_contract(edit, explicit_size):
    call, png = edit
    encoded = base64.b64encode(png).decode()

    def serve(req):
        assert req.method == "POST" and str(req.url) == "https://image.test/v1/infer"
        assert req.headers["Authorization"] == "Bearer test-key"
        expected = {
            "prompt": "paint blue",
            "seed": 7,
            "steps": 8,
            "image": "data:image/png;base64," + encoded,
        }
        if explicit_size:
            expected.update(width=1024, height=1024, resize_response_image=False)
        assert json.loads(req.content) == expected
        return httpx.Response(
            200,
            headers={"x-request-id": "edit-1"},
            json={"artifacts": [{"base64": encoded, "seed": 42, "finishReason": "SUCCESS"}]},
        )

    args = ["--size", "1024x1024"] if explicit_size else []
    reply = call(serve, "--seed", "7", "--num-inference-steps", "8", *args)
    assert reply.exit_code == 0, reply.output
    out = json.loads(reply.stdout)["result"]
    path = Path(out["path"])
    assert path.suffix == ".png" and out["mime"] == "image/png" and path.read_bytes() == png
    assert out["effective"]["seed"] == 42 and out["request_id"] == "edit-1"


@pytest.mark.parametrize("case", ["filtered", "invalid-seed", "missing-artifacts"])
def test_native_edit_rejection_preserves_file(edit, tmp_path, case):
    call, png = edit
    out = tmp_path / "keep.png"
    out.write_bytes(b"previous")
    artifact = {"base64": base64.b64encode(png).decode()}
    if case == "filtered":
        artifact["finishReason"] = "CONTENT_FILTERED test-key"
    if case == "invalid-seed":
        artifact["seed"] = "invalid"
    reply = call(
        lambda r: httpx.Response(
            200, json={"artifacts": [] if case == "missing-artifacts" else [artifact]}
        ),
        "--output",
        str(out),
    )
    assert reply.exit_code == 6 and out.read_bytes() == b"previous"
    report = json.loads(reply.stdout)
    assert report["error"]["code"] == "backend_error" and report["job"]["status"] == "failed"
    if case == "filtered":
        assert report["error"]["details"] == {"finish_reason": "CONTENT_FILTERED [REDACTED]"}
        assert (
            report["job"]["error"]["details"] == report["error"]["details"]
            and "test-key" not in reply.stdout
        )
