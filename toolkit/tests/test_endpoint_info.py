# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""--check reads what the endpoint says about itself; jobs record it; Cosmos3 edits are refused."""

import asyncio
import json

import httpx
import pytest

from cosmos_toolkit.endpoint_info import capabilities, describe

MODEL = "nvidia/Cosmos3-Nano"
SNAPSHOT = "/hub/models--nvidia--Cosmos3-Nano/snapshots/" + "a" * 40
CLIENT = httpx.AsyncClient


def vllm(models=(MODEL,), root=MODEL, chat=None):
    """A vLLM server: /v1/models with max_model_len, /version, and no NIM metadata."""

    def serve(request):
        path = request.url.path
        if path == "/v1/models":
            data = [
                {"id": m, "owned_by": "vllm", "root": root, "max_model_len": 262144} for m in models
            ]
            return httpx.Response(200, json={"object": "list", "data": data})
        if path == "/version":
            return httpx.Response(200, json={"version": "0.21.0"})
        if path == "/v1/chat/completions" and chat:
            return chat(request)
        return httpx.Response(404, json={"detail": "Not Found"})

    return serve


def mock(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: CLIENT(transport=transport, **kw))


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (MODEL, {"text2image": True, "predict": True, "image2video": True, "image-edit": False}),
        ("nvidia/Cosmos3-Super-FP8", {"text2image", "predict", "image2video", "image-edit"}),
        ("nvidia/Cosmos3-Super-Text2Image-4Step", {"text2image": True, "image-edit": False}),
        ("nvidia/Cosmos3-Nano-Policy-DROID", {"image-edit": False}),
        ("Qwen/Qwen-Image-Edit", {}),
        (None, {}),
    ],
)
def test_capabilities(model, expected):
    found = capabilities(model)
    assert (set(found) if isinstance(expected, set) else found) == expected


def test_describe_vllm(monkeypatch):
    mock(monkeypatch, vllm(root=SNAPSHOT))
    info = asyncio.run(describe("http://h:8000/v1/chat/completions", None, MODEL))
    assert info == {
        "url": "http://h:8000",
        "reachable": True,
        "name": "vllm",
        "version": "0.21.0",
        "model": MODEL,
        "models": [MODEL],
        "served": True,
        "max_model_len": 262144,
        "revision": "a" * 40,
    }


def test_describe_nim(monkeypatch):
    seen = []

    def serve(request):
        seen.append((request.url.path, request.headers.get("Authorization")))
        routes = {
            "/v1/models": {"data": [{"id": "nvidia/cosmos3-generator", "owned_by": "system"}]},
            "/v1/metadata": {"modelInfo": [{"shortName": "cosmos3"}]},
            "/v1/version": {"release": "2.2.0", "api": "1.0.0"},
        }
        if request.url.path in routes:
            return httpx.Response(200, json=routes[request.url.path])
        return httpx.Response(404)

    mock(monkeypatch, serve)
    from pydantic import SecretStr

    info = asyncio.run(describe("https://nim.test/v1/infer", SecretStr("k"), None))
    assert (info["name"], info["version"]) == ("nim", "2.2.0")
    assert (info["model"], info["served"], info["revision"]) == (
        "nvidia/cosmos3-generator",
        True,
        None,
    )
    assert [path for path, _ in seen] == ["/v1/models", "/v1/metadata", "/v1/version"]
    assert {auth for _, auth in seen} == {"Bearer k"}


def test_describe_unreachable_and_credentials(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    mock(monkeypatch, refuse)
    info = asyncio.run(describe("https://user:pw@h.test/v1", None, MODEL))
    assert info["reachable"] is False and info["name"] is None
    assert info["url"] == "https://h.test"


def test_vlm_check_reports_server_and_config(invoke, monkeypatch, tmp_path):
    mock(monkeypatch, vllm())
    args = ["vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    result = json.loads(reply.output)["result"]
    server = result["server"]
    assert (server["name"], server["version"], server["max_model_len"]) == (
        "vllm",
        "0.21.0",
        262144,
    )
    assert result["capabilities"] == {"fps": False}
    assert result["backend"]["configured"] is False
    assert "settings.vlm.backend to vllm" in result["backend"]["advice"]
    assert result["config"]["file"] == str(tmp_path / "home" / "config.json")
    block = {"endpoint": "http://h:8000/v1", "model": MODEL, "backend": "vllm"}
    assert result["config"]["block"] == {"settings": {"vlm": block}}

    chosen = json.loads(invoke(*args, "--backend", "vllm").output)["result"]
    assert chosen["capabilities"] == {"fps": True} and "advice" not in chosen["backend"]
    human = invoke(*args, "--human").output
    assert "max model len: 262144" in human and "version: 0.21.0" in human


def test_vlm_check_blockers(invoke, monkeypatch):
    mock(monkeypatch, vllm(models=("other/model",)))
    reply = invoke("vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL)
    assert reply.exit_code == 3, reply.output
    blocker = json.loads(reply.output)["result"]["blockers"][0]
    assert blocker["code"] == "configuration" and blocker["next_action"].endswith("other/model")

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    mock(monkeypatch, refuse)
    reply = invoke("vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL)
    assert reply.exit_code == 3
    assert json.loads(reply.output)["result"]["blockers"][0]["code"] == "unreachable"


def test_missing_settings_name_the_config_file(invoke, monkeypatch, tmp_path):
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT", raising=False)
    monkeypatch.delenv("COSMOS_VLM_MODEL", raising=False)
    blocker = json.loads(invoke("vlm", "--check").output)["result"]["blockers"][0]
    assert str(tmp_path / "home" / "config.json") in blocker["next_action"]
    assert "COSMOS_VLM_<FIELD>" in blocker["next_action"]


def test_generate_check_lists_capabilities(invoke, monkeypatch):
    mock(monkeypatch, vllm())
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8001/v1")
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    reply = invoke("generate", "--check")
    assert reply.exit_code == 0, reply.output
    result = json.loads(reply.output)["result"]
    assert result["capabilities"]["image-edit"] is False
    assert result["capabilities"]["text2image"] is True
    assert "generate-media recipe" in result["capability_source"]
    assert result["server"]["name"] == "vllm" and "advice" not in result["backend"]


def test_cosmos3_image_edit_refused_before_sending(invoke, monkeypatch, tmp_path):
    def forbidden(request):
        pytest.fail("No request expected")

    mock(monkeypatch, forbidden)
    image = tmp_path / "in.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    args = ["generate", "image-edit", "--image", str(image), "--prompt", "blue"]
    args += ["--endpoint", "http://h:8001/v1", "--model", MODEL]
    reply = invoke(*args)
    assert reply.exit_code == 2, reply.output
    assert "cannot edit images" in json.loads(reply.stdout)["error"]["message"]


@pytest.mark.server_record
def test_job_records_its_server(invoke, monkeypatch, runtime):
    def chat(request):
        reply = {"choices": [{"message": {"content": "a ball"}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=reply)

    mock(monkeypatch, vllm(chat=chat))
    args = ["vlm", "--prompt", "What moves?", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    job_id = json.loads(reply.stdout)["job"]["job_id"]
    records = [o for o in runtime.jobstore.observations(job_id) if o["record_type"] == "server"]
    assert [o["data"] for o in records] == [
        {
            "name": "vllm",
            "version": "0.21.0",
            "model": MODEL,
            "served": True,
            "max_model_len": 262144,
            "revision": None,
        }
    ]
