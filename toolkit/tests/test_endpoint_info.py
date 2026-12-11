# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""--check reads what the endpoint says about itself; jobs record it; Cosmos3 edits are refused."""

import asyncio
import base64
import json

import httpx
import pytest
from pydantic import SecretStr

from cosmos_toolkit import endpoint_info
from cosmos_toolkit.endpoint_info import capabilities, describe

MODEL = "nvidia/Cosmos3-Nano"
SNAPSHOT = "/hub/models--nvidia--Cosmos3-Nano/snapshots/" + "a" * 40
CLIENT = httpx.AsyncClient
NANO = {"text2image": True, "predict": True, "image2video": True, "transfer": True}
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(12)).decode("ascii")


def vllm(models=(MODEL,), root=MODEL, seen=None, routes=None):
    """A vLLM server: /v1/models with max_model_len, /version, and no NIM metadata."""

    def serve(request):
        path = request.url.path
        if seen is not None:
            seen.append(path)
        if path == "/v1/models":
            data = [
                {"id": m, "owned_by": "vllm", "root": root, "max_model_len": 262144} for m in models
            ]
            return httpx.Response(200, json={"object": "list", "data": data})
        if path == "/version":
            return httpx.Response(200, json={"version": "0.21.0"})
        if routes and path in routes:
            return routes[path](request)
        return httpx.Response(404, json={"detail": "Not Found"})

    return serve


def nim(kind="generator", models=(MODEL,), seen=None, owner="system"):
    """A Cosmos3 NIM: /v1/models, /v1/metadata with its model_type, and /v1/version."""
    route = "/v1/infer" if kind == "generator" else "/v1/chat/completions"
    routes = {
        "/v1/models": {"data": [{"id": m, "owned_by": owner} for m in models]},
        "/v1/metadata": {"model_type": kind, "inference_endpoint": route},
        "/v1/version": {"release": "2.2.0", "api": "1.0.0"},
    }

    def serve(request):
        if seen is not None:
            seen.append((request.url.path, request.headers.get("Authorization")))
        if request.url.path in routes:
            return httpx.Response(200, json=routes[request.url.path])
        return httpx.Response(404)

    return serve


def under(prefix, serve):
    """The same server behind a reverse proxy that serves it under a path prefix."""

    def proxied(request):
        path = request.url.path
        if not path.startswith(prefix + "/"):
            return httpx.Response(404)
        return serve(httpx.Request(request.method, request.url.copy_with(path=path[len(prefix) :])))

    return proxied


def models(owner, metadata=None):
    """A server that lists MODEL as owned_by owner, with /v1/metadata only when given."""

    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": MODEL, "owned_by": owner}]})
        if request.url.path == "/v1/metadata" and metadata is not None:
            return httpx.Response(200, json=metadata)
        return httpx.Response(404)

    return serve


def chat(request):
    reply = {"choices": [{"message": {"content": "a ball"}, "finish_reason": "stop"}]}
    return httpx.Response(200, json=reply)


def mock(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: CLIENT(transport=transport, **kw))


def check(invoke, *args):
    reply = invoke(*args)
    return reply.exit_code, json.loads(reply.output)["result"]


def servers(runtime, reply):
    job_id = json.loads(reply.stdout)["job"]["job_id"]
    records = runtime.jobstore.observations(job_id)
    return [o["data"] for o in records if o["record_type"] == "server"]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (MODEL, NANO),
        ("nvidia/Cosmos3-Super-FP8", NANO),
        ("/models/Cosmos3-Nano/", NANO),
        ("nvidia/Cosmos3-Edge", {"image2video": True}),
        ("nvidia/Cosmos3-Super-Text2Image", {"text2image": True}),
        ("nvidia/Cosmos3-Super-Image2Video-4Step", {"image2video": True}),
        ("nvidia/Cosmos3-Nano-Policy-DROID", {}),
    ],
)
def test_cosmos3_capabilities(model, expected):
    assert capabilities(model) == expected | {"image-edit": False}


@pytest.mark.parametrize(
    "model",
    ["Qwen/Qwen-Image-Edit", "/data/cosmos3-eval/Qwen-Image-Edit", "cosmos3-demo/FLUX.1", None],
)
def test_other_models_have_no_known_capabilities(model):
    assert capabilities(model) == {}


def test_describe_vllm(monkeypatch):
    seen = []
    mock(monkeypatch, vllm(root=SNAPSHOT, seen=seen))
    info = asyncio.run(describe("http://h:8000/v1/chat/completions", None, MODEL))
    assert info == {
        "url": "http://h:8000",
        "reachable": True,
        "key_rejected": False,
        "name": "vllm",
        "version": "0.21.0",
        "model": MODEL,
        "models": [MODEL],
        "served": True,
        "max_model_len": 262144,
        "revision": "a" * 40,
        "model_type": None,
    }
    assert seen == ["/v1/models", "/v1/metadata", "/version"]


def test_describe_nim(monkeypatch):
    seen = []
    mock(monkeypatch, nim(models=("nvidia/cosmos3-generator",), seen=seen))
    info = asyncio.run(describe("https://nim.test/v1/infer", SecretStr("k"), None))
    assert (info["name"], info["version"], info["model_type"]) == ("nim", "2.2.0", "generator")
    assert (info["model"], info["served"]) == ("nvidia/cosmos3-generator", True)
    assert "inference_endpoint" not in info  # never reported: it may carry a query string
    assert [path for path, _ in seen] == ["/v1/models", "/v1/metadata", "/v1/version"]
    assert {auth for _, auth in seen} == {"Bearer k"}


def test_describe_names_the_server_from_its_models(monkeypatch):
    # Answering /version does not make a server vLLM; the owned_by of its models does.
    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m", "owned_by": "tensorrt_llm"}]})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "1.2.0"})
        return httpx.Response(404)

    mock(monkeypatch, serve)
    info = asyncio.run(describe("http://h:8000/v1", None, "m"))
    assert (info["name"], info["version"]) == ("tensorrt_llm", "1.2.0")


def test_describe_names_a_nim_from_its_metadata(monkeypatch):
    # A NIM whose models say owned_by vllm is still a NIM: /v1/metadata decides.
    mock(monkeypatch, nim(owner="vllm"))
    info = asyncio.run(describe("http://h:8000/v1", None, None))
    assert (info["name"], info["model_type"], info["version"]) == ("nim", "generator", "2.2.0")


def test_describe_keeps_what_earlier_routes_said(monkeypatch):
    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "other", "owned_by": "vllm"}]})
        raise httpx.ReadTimeout("slow", request=request)

    mock(monkeypatch, serve)
    info = asyncio.run(describe("http://h:8000/v1", None, MODEL))
    assert (info["models"], info["served"], info["version"]) == (["other"], False, None)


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
    code, result = check(invoke, *args)
    assert code == 0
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


def test_check_block_drops_credentials(invoke, monkeypatch):
    mock(monkeypatch, vllm())
    endpoint = "http://u:s3cr3t@h:8000/v1?key=t0ken"
    reply = invoke("vlm", "--check", "--endpoint", endpoint, "--model", MODEL)
    assert reply.exit_code == 0, reply.output
    assert "s3cr3t" not in reply.output and "t0ken" not in reply.output
    block = json.loads(reply.output)["result"]["config"]["block"]["settings"]["vlm"]
    assert block["endpoint"] == "http://h:8000/v1"


def test_vlm_check_blockers(invoke, monkeypatch):
    args = ["vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    mock(monkeypatch, vllm(models=("other/model",)))
    code, result = check(invoke, *args)
    blocker = result["blockers"][0]
    assert (code, blocker["code"]) == (3, "configuration")
    assert "one of: other/model; flags and COSMOS_VLM_<FIELD> override" in blocker["next_action"]

    mock(monkeypatch, lambda request: httpx.Response(401))
    code, result = check(invoke, *args)
    blocker = result["blockers"][0]
    assert (code, blocker["code"], blocker["message"]) == (
        3,
        "auth",
        "http://h:8000 requires an API key",
    )
    assert "COSMOS_VLM_API_KEY, or settings.vlm.api_key in" in blocker["next_action"]
    assert '{"env": "NAME"} or {"file": "PATH"}; flags and' in blocker["next_action"]
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "stale")
    code, result = check(invoke, *args)
    assert result["blockers"][0]["message"] == "http://h:8000 rejected the API key"
    monkeypatch.delenv("COSMOS_VLM_API_KEY")

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    mock(monkeypatch, refuse)
    code, result = check(invoke, *args)
    assert (code, result["blockers"][0]["code"]) == (3, "unreachable")


def timeout(request):
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "models",
    [
        timeout,
        lambda request: httpx.Response(500, json={"detail": "loading"}),
        lambda request: httpx.Response(200, text="<html>"),
        lambda request: httpx.Response(200, json={"data": []}),
        lambda request: httpx.Response(404),
    ],
)
def test_check_needs_a_model_list(invoke, monkeypatch, models):
    mock(monkeypatch, models)
    code, result = check(invoke, "vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", "m")
    blocker = result["blockers"][0]
    assert (code, blocker["code"]) == (3, "backend_error")
    assert blocker["message"] == "http://h:8000/v1/models gave no model list"


@pytest.mark.parametrize(
    ("endpoint", "serve", "base"),
    [
        ("http://h:8000", vllm(), "http://h:8000/v1"),
        ("http://h:8000/", vllm(), "http://h:8000/v1"),
        ("http://h:8000/proxy", under("/proxy", vllm()), "http://h:8000/proxy/v1"),
        ("http://h:8000/proxy/", under("/proxy", vllm()), "http://h:8000/proxy/v1"),
    ],
)
def test_check_blocks_an_endpoint_without_v1(invoke, monkeypatch, endpoint, serve, base):
    # The check reads <path>/v1/models, but calls post to a path without /v1 as given.
    mock(monkeypatch, serve)
    code, result = check(invoke, "vlm", "--check", "--endpoint", endpoint, "--model", MODEL)
    blocker = result["blockers"][0]
    assert code == 3 and [b["code"] for b in result["blockers"]] == ["configuration"]
    assert blocker["message"].startswith(endpoint)
    assert blocker["message"].endswith(" has no /v1; calls post to it as given")
    assert f"to its /v1 base, {base}; flags" in blocker["next_action"]
    assert result["config"]["block"]["settings"]["vlm"]["endpoint"] == base


def test_check_cannot_vet_a_route_url_without_v1(invoke, monkeypatch):
    # A known limit: calls post to this route as given, but no models are listed under it.
    mock(monkeypatch, vllm())
    args = ["vlm", "--check", "--endpoint", "http://h:8000/fn/chat", "--model", MODEL]
    code, result = check(invoke, *args)
    assert (code, [b["code"] for b in result["blockers"]]) == (3, ["backend_error"])
    assert result["config"]["block"]["settings"]["vlm"]["endpoint"] == "http://h:8000/fn/chat"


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
    code, result = check(invoke, "generate", "--check")
    assert code == 0
    assert result["capabilities"] == NANO | {"image-edit": False}
    assert "docs/reference/models.md" in result["capability_source"]
    assert result["server"]["name"] == "vllm" and "advice" not in result["backend"]


@pytest.mark.parametrize("endpoint", ["http://h:8000/v1", "http://h:8000/v1/videos/sync"])
def test_generate_check_on_a_nim(invoke, monkeypatch, endpoint):
    # With no backend set, suggest nim at the configured URL's /v1 base, where it adds /infer.
    mock(monkeypatch, nim())
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", endpoint)
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    code, result = check(invoke, "generate", "--check")
    assert code == 0
    block = {"endpoint": "http://h:8000/v1", "model": MODEL, "backend": "nim"}
    assert result["config"]["block"] == {"settings": {"generate": block}}
    advice = result["backend"]["advice"]
    assert "backend to nim and settings.generate.endpoint to http://h:8000/v1 in" in advice

    # The nim backend names no model, so a NIM that lists others is still ready.
    mock(monkeypatch, nim(models=("a", "b")))
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "nim")
    code, result = check(invoke, "generate", "--check")
    assert (code, result["blockers"], result["server"]["served"]) == (0, [], None)


def test_other_metadata_is_not_a_nim(invoke, monkeypatch):
    # Only a model_type makes /v1/metadata a NIM's; an LLM NIM-style answer suggests nothing.
    def serve(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": MODEL, "owned_by": "system"}]})
        if request.url.path == "/v1/metadata":
            return httpx.Response(200, json={"modelInfo": [{"modelUrl": "ngc://x"}]})
        return httpx.Response(404)

    mock(monkeypatch, serve)
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8000/v1")
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    code, result = check(invoke, "generate", "--check")
    assert (code, result["server"]["name"], result["server"]["model_type"]) == (0, "system", None)
    assert "advice" not in result["backend"]


@pytest.mark.parametrize("serve", [vllm(), models("sglang")])
def test_nim_backend_on_a_server_that_is_not_a_nim(invoke, monkeypatch, serve):
    # No model_type in /v1/metadata: advise dropping nim and name the models requests may name.
    mock(monkeypatch, serve)
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8001/v1")
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "nim")
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "missing")
    code, result = check(invoke, "generate", "--check")
    assert (code, result["blockers"]) == (0, [])
    advice = result["backend"]["advice"]
    assert "Remove the nim backend" in advice and advice.endswith(f"model, one of: {MODEL}")
    assert "backend" not in result["config"]["block"]["settings"]["generate"]


def test_nim_backend_on_a_nim_whose_models_say_vllm(invoke, monkeypatch):
    # The nim backend names no model, so a leftover model setting blocks nothing.
    mock(monkeypatch, nim(owner="vllm"))
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8000/v1")
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "nim")
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "foo")
    code, result = check(invoke, "generate", "--check")
    assert (code, result["blockers"], result["server"]["name"]) == (0, [], "nim")
    assert "advice" not in result["backend"]


@pytest.mark.parametrize(
    ("serve", "backend"),
    [
        (models("vllm"), "vllm"),
        (models("nim", {}), "openai"),
        (models("vllm", {"model_type": "reasoner"}), "cosmos_reason_nim"),
    ],
)
def test_vlm_suggests_the_backend_the_server_names(invoke, monkeypatch, serve, backend):
    # owned_by names vLLM; only a model_type in /v1/metadata names a Reason NIM.
    mock(monkeypatch, serve)
    args = ["vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    code, result = check(invoke, *args)
    assert (code, result["config"]["block"]["settings"]["vlm"]["backend"]) == (0, backend)
    assert ("advice" in result["backend"]) == (backend != "openai")


def test_check_refuses_the_wrong_kind_of_nim(invoke, monkeypatch):
    mock(monkeypatch, nim(kind="reasoner"))
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8000/v1/infer")
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "nim")
    code, result = check(invoke, "generate", "--check")
    message = "The endpoint is a reasoner NIM; generate needs a generator NIM"
    assert (code, result["blockers"][0]["message"]) == (3, message)
    assert "advice" not in result["backend"]

    mock(monkeypatch, nim(kind="generator"))
    args = ["vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    code, result = check(invoke, *args)
    message = "The endpoint is a generator NIM; vlm needs a reasoner NIM"
    assert (code, result["blockers"][0]["message"]) == (3, message)
    assert "advice" not in result["backend"]


@pytest.mark.server_record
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
    mock(monkeypatch, vllm(routes={"/v1/chat/completions": chat}))
    args = ["vlm", "--prompt", "What moves?", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    assert servers(runtime, reply) == [
        {
            "name": "vllm",
            "version": "0.21.0",
            "model": MODEL,
            "served": True,
            "max_model_len": 262144,
            "revision": None,
        }
    ]


@pytest.mark.server_record
def test_generate_job_records_its_server(invoke, monkeypatch, runtime, tmp_path):
    def images(request):
        return httpx.Response(200, json={"data": [{"b64_json": PNG}]})

    seen = []
    mock(monkeypatch, vllm(seen=seen, routes={"/v1/images/generations": images}))
    args = ["generate", "text2image", "--prompt", "robot", "--output", str(tmp_path / "a.png")]
    reply = invoke(*args, "--endpoint", "http://h:8000/v1", "--model", MODEL, "--size", "256")
    assert reply.exit_code == 0, reply.output
    assert seen == ["/v1/models", "/v1/metadata", "/version", "/v1/images/generations"]
    assert [s["name"] for s in servers(runtime, reply)] == ["vllm"]


@pytest.mark.server_record
def test_server_record_never_fails_the_job(invoke, monkeypatch, runtime):
    async def broken(*args, **kwargs):
        raise httpx.InvalidURL("Invalid URL component 'path'")

    mock(monkeypatch, vllm(routes={"/v1/chat/completions": chat}))
    monkeypatch.setattr(endpoint_info, "describe", broken)
    args = ["vlm", "--prompt", "What moves?", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    assert servers(runtime, reply) == []
