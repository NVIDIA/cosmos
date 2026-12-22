# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""--check reports the status of each configured binding; jobs record the server configure found."""

import asyncio
import base64
import json

import httpx
import pytest
from pydantic import SecretStr

from cosmos_toolkit import readiness
from cosmos_toolkit.contracts import Action, Empty, Tool
from cosmos_toolkit.endpoint_info import capabilities, describe
from cosmos_toolkit.runtime import Config

MODEL = "nvidia/Cosmos3-Nano"
CLIENT = httpx.AsyncClient
NANO = {"text2image": True, "predict": True, "image2video": True, "transfer": True}


def only(action):
    return dict.fromkeys(NANO, False) | {action: True}


PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(12)).decode("ascii")
ACTIONS = ("image-edit", "image2video", "predict", "text2image", "transfer")
STORED = {
    "http://h:8000/v1": {
        "name": "vllm",
        "version": "0.21.0",
        "models": {MODEL: {"max_model_len": 262144, "revision": "a" * 40}},
    }
}


def vllm(models=(MODEL,), seen=None, routes=None):
    """A vLLM server: /v1/models with max_model_len, and the routes given."""

    def serve(request):
        path = request.url.path
        if seen is not None:
            seen.append(path)
        if path == "/v1/models":
            data = [{"id": m, "owned_by": "vllm", "max_model_len": 262144} for m in models]
            return httpx.Response(200, json={"object": "list", "data": data})
        if routes and path in routes:
            return routes[path](request)
        return httpx.Response(404, json={"detail": "Not Found"})

    return serve


def under(prefix, serve):
    """The same server behind a reverse proxy that serves it under a path prefix."""

    def proxied(request):
        path = request.url.path
        if not path.startswith(prefix + "/"):
            return httpx.Response(404)
        return serve(httpx.Request(request.method, request.url.copy_with(path=path[len(prefix) :])))

    return proxied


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
        # Edge text-to-image and predict stay unknown; models.md rules out Edge transfer.
        ("nvidia/Cosmos3-Edge", {"image2video": True, "transfer": False}),
        ("nvidia/Cosmos3-Super-Text2Image", only("text2image")),
        ("nvidia/Cosmos3-Super-Image2Video-4Step", only("image2video")),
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


def test_describe_reads_only_the_model_list(monkeypatch):
    seen = []
    mock(monkeypatch, vllm(seen=seen))
    info = asyncio.run(describe("http://h:8000/v1/chat/completions", SecretStr("k"), MODEL))
    assert info == {
        "url": "http://h:8000",
        "reachable": True,
        "key_rejected": False,
        "model": MODEL,
        "models": [MODEL],
        "served": True,
        "max_model_len": 262144,
    }
    assert seen == ["/v1/models"]


def test_describe_takes_the_only_model_when_requests_name_none(monkeypatch):
    mock(monkeypatch, vllm(models=("nvidia/cosmos3-generator",)))
    info = asyncio.run(describe("https://nim.test/v1/infer", None, None))
    assert (info["model"], info["served"]) == ("nvidia/cosmos3-generator", True)
    mock(monkeypatch, vllm(models=("a", "b")))
    info = asyncio.run(describe("https://nim.test/v1/infer", None, None))
    assert (info["model"], info["served"]) == (None, None)


def test_describe_unreachable_and_credentials(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    mock(monkeypatch, refuse)
    info = asyncio.run(describe("https://user:pw@h.test/v1", None, MODEL))
    assert info["reachable"] is False and info["url"] == "https://h.test"


def test_vlm_check_reports_the_binding(invoke, monkeypatch, runtime):
    seen = []
    mock(monkeypatch, vllm(seen=seen))
    args = ["vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    code, result = check(invoke, *args)
    assert code == 0 and seen == ["/v1/models"]
    assert result["capabilities"] == {"fps": False}
    assert (result["endpoint"], result["model"], result["backend"]) == (
        "http://h:8000/v1",
        MODEL,
        "openai",
    )
    server = result["server"]
    assert (server["reachable"], server["served"], server["max_model_len"]) == (True, True, 262144)
    assert (server["name"], server["version"]) == (None, None)  # configure never saw it
    assert not {"advice", "config", "functions"} & set(result)

    # The server configure stored is reported as stored; the check reads no more routes.
    runtime.save(Config(servers=STORED))
    code, result = check(invoke, *args, "--backend", "vllm")
    assert (result["server"]["name"], result["server"]["version"]) == ("vllm", "0.21.0")
    assert result["capabilities"] == {"fps": True} and seen == ["/v1/models"] * 2
    human = invoke(*args, "--human").output
    assert "max model len: 262144" in human and "version: 0.21.0" in human


def test_failed_vlm_check_preserves_error_and_report_with_or_without_overrides(
    invoke, monkeypatch, runtime
):
    endpoint = "http://h:8000/v1"
    runtime.save(Config(settings={"vlm": {"endpoint": endpoint, "model": MODEL}}))
    seen = []
    mock(monkeypatch, vllm(models=("other/model",), seen=seen))

    plain = invoke("vlm", "--check")
    overridden = invoke("vlm", "--check", "--endpoint", endpoint)
    assert plain.exit_code == overridden.exit_code == 3
    report = json.loads(plain.stdout)
    assert report == json.loads(overridden.stdout)
    assert report["ok"] is False and report["result"]["ready"] is False
    assert report["error"] == {
        "code": "configuration",
        "message": "Tool is not ready; see blockers",
    }
    assert report["result"]["blockers"][0]["message"] == f"The endpoint does not serve {MODEL}"
    assert seen == ["/v1/models"] * 2
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_builtin_vlm_reports_probe_unavailable_after_a_successful_check(
    invoke, monkeypatch, runtime
):
    runtime.save(Config(settings={"vlm": {"endpoint": "http://h:8000/v1", "model": MODEL}}))
    seen = []
    mock(monkeypatch, vllm(seen=seen))

    ready = invoke("vlm", "--check")
    assert ready.exit_code == 0, ready.output
    assert json.loads(ready.stdout)["result"]["ready"] is True

    probe = invoke("vlm", "--probe")
    assert probe.exit_code == 3, probe.output
    result = json.loads(probe.stdout)["result"]
    assert result["ready"] is False
    assert [(b["code"], b["message"]) for b in result["blockers"]] == [
        ("probe_unavailable", "This tool has no end-to-end probe")
    ]
    assert seen == ["/v1/models"] * 2
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_check_drops_credentials(invoke, monkeypatch):
    mock(monkeypatch, vllm())
    endpoint = "http://u:s3cr3t@h:8000/v1?key=t0ken"
    reply = invoke("vlm", "--check", "--endpoint", endpoint, "--model", MODEL)
    assert reply.exit_code == 0, reply.output
    assert "s3cr3t" not in reply.output and "t0ken" not in reply.output
    assert json.loads(reply.output)["result"]["endpoint"] == "http://h:8000/v1"


def test_check_sends_the_endpoint_query_as_calls_do(invoke, monkeypatch):
    # A gateway that routes by a query parameter; the check still reports no query.
    seen = []

    def gateway(request):
        seen.append(str(request.url))
        if request.url.params.get("tenant") != "a":
            return httpx.Response(404)
        return vllm(routes={"/v1/chat/completions": chat})(request)

    mock(monkeypatch, gateway)
    args = ["--endpoint", "http://h:8000/v1?tenant=a", "--model", MODEL]
    code, result = check(invoke, "vlm", "--check", *args)
    assert (code, result["blockers"], result["endpoint"]) == (0, [], "http://h:8000/v1")
    reply = invoke("vlm", "--prompt", "What moves?", *args)
    assert reply.exit_code == 0, reply.output
    assert seen == [
        "http://h:8000/v1/models?tenant=a",
        "http://h:8000/v1/chat/completions?tenant=a",
    ]


def test_vlm_check_blockers(invoke, monkeypatch, tmp_path):
    args = ["vlm", "--check", "--endpoint", "http://h:8000/v1", "--model", MODEL]
    mock(monkeypatch, vllm(models=("other/model",)))
    code, result = check(invoke, *args)
    blocker = result["blockers"][0]
    assert (code, blocker["code"]) == (3, "configuration")
    file = tmp_path / "home" / "config.yaml"
    assert blocker["next_action"] == (
        f"Set the model in {file} to one of: other/model; flags and COSMOS_VLM_<FIELD> "
        "override the file"
    )

    mock(monkeypatch, lambda request: httpx.Response(401))
    code, result = check(invoke, *args)
    blocker = result["blockers"][0]
    assert (code, blocker["code"], blocker["message"]) == (
        3,
        "auth",
        "http://h:8000 requires an API key",
    )
    assert blocker["next_action"].startswith(
        "Run cosmos configure --endpoint http://h:8000/v1 --api-key-env NAME"
    )
    assert "set api_key in" in blocker["next_action"]
    # A key in config.yaml goes only to the endpoint beside it.
    assert '{"file": "PATH"} with the endpoint beside it;' in blocker["next_action"]
    assert blocker["next_action"].endswith("COSMOS_VLM_API_KEY sets one key for every function")
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "stale")
    code, result = check(invoke, *args)
    assert result["blockers"][0]["message"] == "http://h:8000 rejected the API key"
    monkeypatch.delenv("COSMOS_VLM_API_KEY")

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    mock(monkeypatch, refuse)
    code, result = check(invoke, *args)
    blocker = result["blockers"][0]
    assert (code, blocker["code"]) == (3, "unreachable")
    assert blocker["next_action"].startswith("Start the server, or run cosmos configure")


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
    assert blocker["next_action"].startswith(f"Run cosmos configure --endpoint {base}, or set")


def test_check_cannot_vet_a_route_url_without_v1(invoke, monkeypatch):
    # A known limit: calls post to this route as given, but no models are listed under it.
    mock(monkeypatch, vllm())
    args = ["vlm", "--check", "--endpoint", "http://h:8000/fn/chat", "--model", MODEL]
    code, result = check(invoke, *args)
    assert (code, [b["code"] for b in result["blockers"]]) == (3, ["backend_error"])


def test_missing_settings_name_configure_and_the_config_file(invoke, monkeypatch, tmp_path):
    monkeypatch.delenv("COSMOS_VLM_ENDPOINT", raising=False)
    monkeypatch.delenv("COSMOS_VLM_MODEL", raising=False)
    blocker = json.loads(invoke("vlm", "--check").output)["result"]["blockers"][0]
    assert blocker["next_action"].startswith("Run cosmos configure --endpoint")
    assert str(tmp_path / "home" / "config.yaml") in blocker["next_action"]
    assert "COSMOS_VLM_<FIELD>" in blocker["next_action"]


def test_generate_check_with_one_binding_for_every_action(invoke, monkeypatch):
    # Settings for the whole tool bind every action to the same endpoint: one request, and the
    # model's capabilities, as before per-action settings.
    seen = []
    mock(monkeypatch, vllm(seen=seen))
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8001/v1")
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    code, result = check(invoke, "generate", "--check")
    assert (code, result["blockers"], seen) == (0, [], ["/v1/models"])
    assert result["capabilities"] == NANO | {"image-edit": False}
    assert "functions" not in result and result["backend"] is None
    # A binding with a blocker is capable of nothing, as when each action has its own.
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8001")
    code, result = check(invoke, "generate", "--check")
    assert code == 3 and set(result["capabilities"].values()) == {False}
    # Only the binding's own blocker: the check does not add that no action can run.
    assert len(result["blockers"]) == 1


def test_check_applies_the_backend_rule_of_the_call(invoke, monkeypatch, tmp_path):
    # The call refuses a backend its action does not run on, before any request. Checking that
    # action says so; checking the tool marks the action not capable.
    seen = []
    mock(monkeypatch, vllm(seen=seen))
    args = ["--endpoint", "http://h:8001/v1", "--model", MODEL, "--backend", "openai.video.sync"]
    code, result = check(invoke, "generate", "text2image", "--check", *args)
    messages = [b["message"] for b in result["blockers"]]
    assert code == 3
    assert messages == ["The model or backend these settings name cannot run text2image"]
    output = ["--output", str(tmp_path / "a.png")]
    reply = invoke("generate", "text2image", "--prompt", "robot", *output, *args)
    assert reply.exit_code == 2, reply.output
    error = json.loads(reply.stdout)["error"]["message"]
    assert error == "Text-to-image requires an image generation backend"
    assert seen == ["/v1/models"]
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://h:8001/v1")
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "openai.video.sync")
    code, result = check(invoke, "generate", "--check")
    assert (code, result["blockers"]) == (0, [])
    assert result["capabilities"] == NANO | {"text2image": False, "image-edit": False}


def test_generate_check_reports_configured_actions(invoke, monkeypatch, runtime):
    # Actions bound to two servers: each is checked once, and a down server blocks only its own.
    def serve(request):
        if request.url.host == "down":
            raise httpx.ConnectError("refused", request=request)
        return vllm()(request)

    mock(monkeypatch, serve)
    video = {"endpoint": "http://h:8001/v1", "model": MODEL, "backend": "openai.video.sync"}
    edit = {"endpoint": "http://down:8002/v1", "model": "q", "backend": "openai.images.edits"}
    actions = dict.fromkeys(("image2video", "predict"), video) | {"image-edit": edit}
    runtime.save(Config(settings={"generate": {"actions": actions}}))
    code, result = check(invoke, "generate", "--check")
    assert code == 3 and [b["code"] for b in result["blockers"]] == ["unreachable"]
    assert result["capabilities"] == {"image2video": True, "predict": True, "image-edit": False}
    assert result["functions"]["predict"]["backend"] == "openai.video.sync"
    assert result["functions"]["image-edit"]["server"]["reachable"] is False

    # One action's check reads only that action's binding; flags override it.
    code, result = check(invoke, "generate", "predict", "--check")
    assert (code, result["backend"], result["endpoint"]) == (
        0,
        "openai.video.sync",
        video["endpoint"],
    )
    args = ["generate", "predict", "--check", "--backend", "openai.video.async"]
    assert check(invoke, *args)[1]["backend"] == "openai.video.async"
    code, result = check(invoke, "generate", "text2image", "--check")
    assert code == 3 and result["blockers"][0]["code"] == "configuration"

    # An action with settings of its own that do not resolve is a blocker, not left out.
    broken = video | {"api_key": {"env": "UNSET_KEY"}}
    runtime.save(Config(settings={"generate": {"actions": actions | {"transfer": broken}}}))
    code, result = check(invoke, "generate", "--check")
    messages = [b["message"] for b in result["blockers"]]
    assert code == 3 and "transfer: Cannot read secret reference" in messages
    assert result["capabilities"]["transfer"] is False and "transfer" not in result["functions"]
    assert result["capabilities"]["predict"] is True

    # A reachable binding whose model does not run the action is not capable of it, and with no
    # other action configured the tool is not ready.
    cosmos3_edit = video | {"backend": "openai.images.edits"}
    runtime.save(Config(settings={"generate": {"actions": {"image-edit": cosmos3_edit}}}))
    code, result = check(invoke, "generate", "--check")
    messages = [b["message"] for b in result["blockers"]]
    assert messages == ["No generate action can run with the model or backend its settings name"]
    assert (code, result["capabilities"]) == (3, {"image-edit": False})
    # Checking that action alone says it cannot run, as the call would.
    code, result = check(invoke, "generate", "image-edit", "--check")
    messages = [b["message"] for b in result["blockers"]]
    assert messages == ["The model or backend these settings name cannot run image-edit"]
    # Its backend is one no other action runs on.
    assert code == 3 and result["capabilities"] == dict.fromkeys(ACTIONS, False)

    # Actions left to a binding for the whole tool are configured: when it does not resolve,
    # each is a blocker. A setting for the whole tool other than an endpoint binds nothing.
    own = {"actions": {"image-edit": cosmos3_edit}}
    runtime.save(Config(settings={"generate": broken | own}))
    code, result = check(invoke, "generate", "--check")
    messages = [b["message"] for b in result["blockers"]]
    assert code == 3 and "predict: Cannot read secret reference" in messages
    runtime.save(Config(settings={"generate": {"video_url_mode": "reference"} | own}))
    code, result = check(invoke, "generate", "--check")
    # Only image-edit is configured, and Cosmos3 does not edit images.
    assert (code, list(result["functions"])) == (3, ["image-edit"])
    assert result["capabilities"] == {"image-edit": False}
    # An endpoint set for the whole tool counts even when it is not a valid one.
    runtime.save(Config(settings={"generate": {"endpoint": ""} | own}))
    code, result = check(invoke, "generate", "--check")
    assert code == 3 and result["capabilities"]["transfer"] is False


def test_generate_check_is_not_ready_when_no_action_can_run(invoke, monkeypatch, runtime):
    # The tool's check agrees with its actions' checks: it is ready while one of them can run.
    mock(monkeypatch, vllm())
    video = {"endpoint": "http://h:8001/v1", "model": MODEL, "backend": "openai.video.sync"}
    runtime.save(Config(settings={"generate": {"actions": {"text2image": video}}}))
    code, result = check(invoke, "generate", "--check")
    messages = [b["message"] for b in result["blockers"]]
    assert (code, result["ready"]) == (3, False)
    assert messages == ["No generate action can run with the model or backend its settings name"]
    assert check(invoke, "generate", "text2image", "--check")[0] == 3
    actions = dict.fromkeys(("text2image", "predict"), video)
    runtime.save(Config(settings={"generate": {"actions": actions}}))
    code, result = check(invoke, "generate", "--check")
    assert (code, result["capabilities"]) == (0, {"text2image": False, "predict": True})

    # Settings for the whole tool, with a backend no action runs on.
    runtime.save(Config())
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", video["endpoint"])
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "openai.images.edits")
    code, result = check(invoke, "generate", "--check")
    assert code == 3 and set(result["capabilities"].values()) == {False}


def test_a_plugin_check_keeps_its_own_capability_values(runtime):
    # Core changes an action's capability only when the binding has a blocker.
    async def run(ctx, inputs, settings):
        raise NotImplementedError

    class Export(Tool):
        name = "export"
        summary = "Export"
        actions = {"export": Action(Empty, Empty, run, "Export")}

        async def check(self, ctx, settings):
            return {"capabilities": {"export": None}, "blockers": []}

    result = asyncio.run(readiness.check(runtime, Export(), action="export"))
    assert (result["ready"], result["capabilities"]) == (True, {"export": None})


def test_a_tool_check_runs_no_probe_when_no_action_can_run(runtime):
    probes = []

    async def run(ctx, inputs, settings):
        raise NotImplementedError

    class Pair(Tool):
        name = "pair"
        summary = "Pair"
        actions = {
            "one": Action(Empty, Empty, run, "One"),
            "two": Action(Empty, Empty, run, "Two"),
        }

        async def check(self, ctx, settings):
            return {"capabilities": {"one": False, "two": False}, "blockers": []}

        async def probe(self, ctx, settings):
            probes.append(settings)
            return {}

    result = asyncio.run(readiness.check(runtime, Pair(), probe=True))
    assert (result["ready"], probes) == (False, [])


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


def test_job_records_the_configured_server(invoke, monkeypatch, runtime):
    seen = []
    mock(monkeypatch, vllm(seen=seen, routes={"/v1/chat/completions": chat}))
    args = [
        "vlm",
        "--prompt",
        "What moves?",
        "--endpoint",
        "http://h:8000/v1",
        "--model",
        MODEL,
    ]
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    assert servers(runtime, reply) == [] and seen == ["/v1/chat/completions"]

    runtime.save(Config(servers=STORED))
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    assert seen == ["/v1/chat/completions"] * 2  # the record sends nothing
    assert servers(runtime, reply) == [
        {
            "name": "vllm",
            "version": "0.21.0",
            "model": MODEL,
            "served": True,
            "max_model_len": 262144,
            "revision": "a" * 40,
        }
    ]
    # A model configure did not bind is not known to be served.
    reply = invoke(*args[:-1], "other/model")
    assert [s["served"] for s in servers(runtime, reply)] == [None]


def test_generate_job_records_the_configured_server(invoke, monkeypatch, runtime, tmp_path):
    def images(request):
        return httpx.Response(200, json={"data": [{"b64_json": PNG}]})

    seen = []
    mock(monkeypatch, vllm(seen=seen, routes={"/v1/images/generations": images}))
    runtime.save(Config(servers=STORED))
    args = ["generate", "text2image", "--prompt", "robot", "--output", str(tmp_path / "a.png")]
    reply = invoke(*args, "--endpoint", "http://h:8000/v1", "--model", MODEL, "--size", "256")
    assert reply.exit_code == 0, reply.output
    assert seen == ["/v1/images/generations"]
    assert [s["name"] for s in servers(runtime, reply)] == ["vllm"]
