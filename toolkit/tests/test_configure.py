# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""cosmos configure reads what a server says about itself and binds its functions in config.yaml.

The vLLM and vLLM-Omni answers below are the ones the servers gave on 2026-12-11 (vLLM 0.21.0,
vLLM-Omni 0.31.0). The TensorRT-LLM ones follow trtllm-serve's source; the NIM ones follow the
Cosmos3 NIM recipe (skills/cosmos3-inference-nim). Neither was run against a live server.
"""

import base64
import json

import httpx
import pytest
import yaml
from pydantic import SecretStr, create_model

from cosmos_toolkit.contracts import Tool, ToolkitError
from cosmos_toolkit.generate import GENERATE_TOOL
from cosmos_toolkit.runtime import Config, Runtime
from cosmos_toolkit.vlm import VLM_TOOL

MODEL = "nvidia/Cosmos3-Nano"
CLIENT = httpx.AsyncClient
VIDEO = ("image2video", "predict", "transfer")
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(12)).decode("ascii")


def openapi(*posts):
    paths = {path: {"post": {}} for path in posts} | {"/v1/models": {"get": {}}}
    return {"openapi": "3.1.0", "info": {"title": "FastAPI"}, "paths": paths}


def listing(*models, owner="vllm", max_model_len=262144):
    return {"data": [{"id": m, "owned_by": owner, "max_model_len": max_model_len} for m in models]}


VLLM = {
    "/v1/models": listing(MODEL),
    "/version": {"version": "0.21.0"},
    "/openapi.json": openapi("/v1/chat/completions", "/v1/completions", "/v1/responses"),
}
OMNI = {
    "/v1/models": listing(MODEL, max_model_len=None),
    "/version": {"version": "0.31.0"},
    "/openapi.json": openapi(
        "/v1/chat/completions",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/videos",
        "/v1/videos/sync",
        "/v1/audio/speech",
    ),
}
TRTLLM_VISUAL = {
    "/v1/models": {"data": [{"id": "Cosmos3-Nano", "owned_by": "tensorrt_llm"}]},
    "/version": {"version": "1.3.0rc27"},
    "/openapi.json": openapi(
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/videos",
        "/v1/videos/sync",
        "/v1/videos/generations",
    ),
}
TRTLLM_LLM = TRTLLM_VISUAL | {
    "/openapi.json": openapi("/v1/chat/completions", "/v1/completions", "/v1/messages")
}


def nim(kind):
    route = "/v1/infer" if kind == "generator" else "/v1/chat/completions"
    return {
        "/v1/models": {"data": [{"id": "nvidia/cosmos3", "owned_by": "system"}]},
        "/v1/metadata": {"model_type": kind, "inference_endpoint": route},
        "/v1/version": {"release": "2.2.0", "api": "1.0.0"},
        "/openapi.json": openapi(route),
    }


def mock(monkeypatch, spec, seen=None, prefix=""):
    """Serve GET answers by path and (method, path) handlers, under an optional proxy prefix."""

    def handle(request):
        path = request.url.path
        if seen is not None:
            seen.append((request.method, path, request.headers.get("Authorization")))
        if not path.startswith(prefix + "/"):
            return httpx.Response(404)
        path = path[len(prefix) :]
        if request.method == "GET" and path in spec:
            return httpx.Response(200, json=spec[path])
        if (request.method, path) in spec:
            return spec[(request.method, path)](request)
        return httpx.Response(404, json={"detail": "Not Found"})

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: CLIENT(transport=transport, **kw))


def configure(invoke, url, *args):
    reply = invoke("configure", "--endpoint", url, *args)
    return reply.exit_code, json.loads(reply.output)


def saved(runtime):
    return yaml.safe_load(runtime.config_path.read_text())


def test_vllm_binds_vlm(invoke, monkeypatch, runtime):
    seen = []
    mock(monkeypatch, VLLM, seen)
    code, out = configure(invoke, "http://h:8000/v1")
    assert code == 0, out
    result = out["result"]
    assert (result["configured"], result["skipped"]) == ({"vlm": "vllm"}, {})
    assert result["server"] == {
        "name": "vllm",
        "version": "0.21.0",
        "model_type": None,
        "model": MODEL,
        "models": [MODEL],
        "max_model_len": 262144,
        "revision": None,
    }
    assert result["next_action"] == "Run cosmos vlm check"
    # Metadata routes only, never inference.
    assert [(m, p) for m, p, _ in seen] == [
        ("GET", "/v1/models"),
        ("GET", "/v1/metadata"),
        ("GET", "/version"),
        ("GET", "/openapi.json"),
    ]
    vlm = {"endpoint": "http://h:8000/v1", "model": MODEL, "api_key": None, "backend": "vllm"}
    assert saved(runtime)["settings"] == {"vlm": vlm}
    assert saved(runtime)["servers"]["http://h:8000/v1"]["models"][MODEL]["max_model_len"] == 262144


def test_vllm_omni_binds_each_generate_action(invoke, monkeypatch, runtime):
    # vLLM-Omni lists a chat route beside its media routes; it is a generator, not a VLM.
    mock(monkeypatch, OMNI)
    code, out = configure(invoke, "http://h:8001/v1")
    assert code == 0, out
    generate = {"text2image": "openai.images.generations"} | dict.fromkeys(
        VIDEO, "openai.video.sync"
    )
    assert out["result"]["configured"] == {"generate": generate}
    assert out["result"]["skipped"] == {"image-edit": f"{MODEL} cannot run image-edit"}
    assert out["result"]["server"]["name"] == "vllm-omni"
    assert "vlm" not in saved(runtime)["settings"]

    # Each action uses its own backend; flags and COSMOS_GENERATE_<FIELD> override it.
    assert runtime.settings(GENERATE_TOOL, {}, "text2image").backend == "openai.images.generations"
    assert runtime.settings(GENERATE_TOOL, {}, "predict").backend == "openai.video.sync"
    flag = runtime.settings(GENERATE_TOOL, {"backend": "openai.video.async"}, "predict")
    assert flag.backend == "openai.video.async"
    monkeypatch.setenv("COSMOS_GENERATE_BACKEND", "nim")
    assert runtime.settings(GENERATE_TOOL, {}, "text2image").backend == "nim"


@pytest.mark.parametrize(
    ("spec", "configured"),
    [
        (
            TRTLLM_VISUAL,
            {
                "generate": {"text2image": "trtllm.images.generations"}
                | dict.fromkeys(VIDEO, "openai.video.sync")
            },
        ),
        (TRTLLM_LLM, {"vlm": "openai"}),
    ],
)
def test_tensorrt_llm(invoke, monkeypatch, spec, configured):
    mock(monkeypatch, spec)
    code, out = configure(invoke, "http://h:8000/v1")
    assert code == 0, out
    assert out["result"]["configured"] == configured
    assert (out["result"]["server"]["name"], out["result"]["server"]["version"]) == (
        "trtllm",
        "1.3.0rc27",
    )


@pytest.mark.parametrize(
    ("kind", "configured"),
    [
        ("generator", {"generate": dict.fromkeys(("text2image", *VIDEO), "nim")}),
        ("reasoner", {"vlm": "cosmos_reason_nim"}),
    ],
)
def test_nim(invoke, monkeypatch, kind, configured):
    # /v1/metadata names a NIM's kind; its version is under /v1.
    seen = []
    mock(monkeypatch, nim(kind), seen)
    code, out = configure(invoke, "http://h:8000/v1")
    assert code == 0, out
    server = out["result"]["server"]
    assert out["result"]["configured"] == configured
    assert (server["name"], server["version"], server["model_type"]) == ("nim", "2.2.0", kind)
    assert [p for _, p, _ in seen] == ["/v1/models", "/v1/metadata", "/v1/version", "/openapi.json"]


@pytest.mark.parametrize(
    ("kind", "own", "other"),
    [("generator", "/infer", "/chat/completions"), ("reasoner", "/chat/completions", "/infer")],
)
def test_a_nim_route_url_must_be_its_own(invoke, monkeypatch, kind, own, other):
    # With no route list, a full route URL binds only the NIM function that posts to it.
    mock(monkeypatch, {k: v for k, v in nim(kind).items() if k != "/openapi.json"})
    code, out = configure(invoke, f"http://h:8000/v1{other}")
    assert code == 2 and out["error"]["message"].endswith("no route of nim matches")
    assert configure(invoke, f"http://h:8000/v1{own}")[0] == 0


def test_a_full_route_binds_only_its_functions(invoke, monkeypatch, runtime):
    mock(monkeypatch, OMNI)
    configure(invoke, "http://h:8001/v1")
    # An edit model beside Cosmos3: its route binds image-edit and leaves the others.
    mock(monkeypatch, OMNI | {"/v1/models": listing("Qwen/Qwen-Image-Edit", max_model_len=None)})
    code, out = configure(invoke, "http://h:8002/v1/images/edits")
    assert code == 0, out
    assert out["result"]["configured"] == {"generate": {"image-edit": "openai.images.edits"}}
    actions = saved(runtime)["settings"]["generate"]["actions"]
    assert actions["image-edit"]["endpoint"] == "http://h:8002/v1"
    assert actions["image-edit"]["model"] == "Qwen/Qwen-Image-Edit"
    assert actions["predict"]["endpoint"] == "http://h:8001/v1"

    mock(monkeypatch, OMNI)
    code, out = configure(invoke, "http://h:8001/v1/videos")
    assert out["result"]["configured"] == {"generate": dict.fromkeys(VIDEO, "openai.video.async")}
    code, out = configure(invoke, "http://h:8001/v1/infer")
    assert (code, out["error"]["message"]) == (2, "http://h:8001/v1 serves no POST /infer")
    code, out = configure(invoke, "http://h:8001/v1/images/edits")
    assert code == 2 and out["error"]["message"].endswith(f"{MODEL} cannot run image-edit")


def test_without_a_route_list_name_the_route(invoke, monkeypatch, runtime):
    mock(monkeypatch, {k: v for k, v in VLLM.items() if k != "/openapi.json"})
    code, out = configure(invoke, "http://h:8000/v1")
    assert code == 2 and "pass the full route URL of each function" in out["error"]["message"]
    assert not runtime.config_path.exists()
    code, out = configure(invoke, "http://h:8000/v1/chat/completions")
    assert (code, out["result"]["configured"]) == (0, {"vlm": "vllm"})
    assert saved(runtime)["settings"]["vlm"]["endpoint"] == "http://h:8000/v1"


def test_model_choice(invoke, monkeypatch, runtime):
    mock(monkeypatch, VLLM | {"/v1/models": listing("a", "b")})
    code, out = configure(invoke, "http://h:8000/v1")
    message = "Pass --model with one of the models http://h:8000/v1 serves: a, b"
    assert (code, out["error"]["message"]) == (2, message)
    assert configure(invoke, "http://h:8000/v1", "--model", "c")[0] == 2
    code, out = configure(invoke, "http://h:8000/v1", "--model", "b")
    assert (code, out["result"]["server"]["model"]) == (0, "b")
    # Only the model bound is stored: a gateway's whole list stays out of config.yaml.
    assert list(saved(runtime)["servers"]["http://h:8000/v1"]["models"]) == ["b"]
    configure(invoke, "http://h:8000/v1", "--model", "a")
    assert set(saved(runtime)["servers"]["http://h:8000/v1"]["models"]) == {"a", "b"}


def test_errors(invoke, monkeypatch, runtime):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    transport = httpx.MockTransport(refuse)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: CLIENT(transport=transport, **kw))
    code, out = configure(invoke, "http://h:8000/v1")
    assert (code, out["error"]["code"]) == (4, "unreachable")

    mock(monkeypatch, {("GET", "/v1/models"): lambda request: httpx.Response(401)})
    code, out = configure(invoke, "http://h:8000/v1")
    assert (code, out["error"]["code"]) == (3, "auth")
    assert out["error"]["message"] == "http://h:8000 requires an API key: pass --api-key-env"
    code, out = configure(invoke, "http://h:8000/v1", "--api-key-env", "UNSET_KEY")
    assert (code, out["error"]["message"]) == (3, "Missing UNSET_KEY")
    assert configure(invoke, "http://u:p@h:8000/v1")[0] == 2
    assert configure(invoke, "http://h:8000/v1?key=x")[0] == 2
    mock(monkeypatch, VLLM | {"/v1/models": {"data": []}})
    assert configure(invoke, "http://h:8000/v1")[1]["error"]["code"] == "backend_error"
    assert not runtime.config_path.exists()


def test_the_api_key_is_stored_as_a_reference(invoke, monkeypatch, runtime):
    seen = []
    monkeypatch.setenv("MODEL_KEY", "s3cr3t")
    mock(monkeypatch, VLLM, seen)
    code, out = configure(invoke, "http://h:8000/v1", "--api-key-env", "MODEL_KEY")
    assert code == 0, out
    assert {auth for _, _, auth in seen} == {"Bearer s3cr3t"}
    assert "s3cr3t" not in runtime.config_path.read_text()
    assert saved(runtime)["settings"]["vlm"]["api_key"] == {"env": "MODEL_KEY"}
    assert runtime.settings(VLM_TOOL, {}).api_key.get_secret_value() == "s3cr3t"
    # Configuring again without a key stores none.
    configure(invoke, "http://h:8000/v1")
    assert saved(runtime)["settings"]["vlm"]["api_key"] is None
    # A generate key set for every action is not sent to a server bound without one.
    every = {"endpoint": "http://k/v1", "model": "edit", "api_key": {"env": "MODEL_KEY"}}
    runtime.save(Config(settings={"generate": every}))
    mock(monkeypatch, OMNI)
    configure(invoke, "http://h:8001/v1")
    assert runtime.settings(GENERATE_TOOL, {}, "predict").api_key is None
    assert runtime.settings(GENERATE_TOOL, {}, "image-edit").api_key.get_secret_value() == "s3cr3t"
    # A key in the environment goes to every function; configure says the environment wins.
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "hosted-key")
    code, out = configure(invoke, "http://h:8001/v1")
    ending = "COSMOS_GENERATE_API_KEY override config.yaml on every call"
    assert out["result"]["next_action"].endswith(ending)


def test_behind_a_proxy_prefix(invoke, monkeypatch, runtime):
    # The server lists its own paths from /v1, whatever prefix the proxy serves it under.
    seen = []
    mock(monkeypatch, VLLM, seen, prefix="/proxy")
    code, out = configure(invoke, "http://h:8000/proxy/v1")
    assert (code, out["result"]["configured"]) == (0, {"vlm": "vllm"})
    assert ("GET", "/proxy/openapi.json", None) in seen
    assert saved(runtime)["settings"]["vlm"]["endpoint"] == "http://h:8000/proxy/v1"


def test_help_shows_what_configure_bound(invoke, monkeypatch, runtime):
    mock(monkeypatch, OMNI)
    configure(invoke, "http://h:8001/v1")
    mock(monkeypatch, VLLM)
    configure(invoke, "http://h:8000/v1")
    text = "".join(invoke("--help").output.split())  # whatever the wrapping
    for line in (
        f"text2image: {MODEL} at http://h:8001/v1 (vllm-omni 0.31.0) via openai.images.generations",
        f"image2video, predict, transfer: {MODEL} at http://h:8001/v1 (vllm-omni 0.31.0) via "
        "openai.video.sync",
        f"Configured: {MODEL} at http://h:8000/v1 (vllm 0.21.0) via vllm",
    ):
        assert "".join(line.split()) in text
    # Actions with no settings of their own use the tool's; credentials never show.
    config = runtime.config()
    config.settings["generate"] |= {"endpoint": "http://u:s3cr3t@h:9000/v1?key=t0ken", "model": "m"}
    runtime.save(config)
    text = "".join(invoke("--help").output.split())
    assert "otheractions:mathttp://h:9000/v1" in text
    assert "s3cr3t" not in text and "t0ken" not in text
    runtime.config_path.write_text("settings: [unclosed")
    reply = invoke("--help")
    assert reply.exit_code == 0 and "Configured" not in reply.output


def test_calls_and_checks_use_each_action_binding(invoke, monkeypatch, runtime, tmp_path):
    seen = []

    def images(request):
        return httpx.Response(200, json={"data": [{"b64_json": PNG}]})

    mock(monkeypatch, OMNI | {("POST", "/v1/images/generations"): images}, seen)
    configure(invoke, "http://h:8001/v1")
    seen.clear()
    args = ["generate", "text2image", "--prompt", "robot", "--output", str(tmp_path / "a.png")]
    reply = invoke(*args)
    assert reply.exit_code == 0, reply.output
    assert [(m, p) for m, p, _ in seen] == [("POST", "/v1/images/generations")]
    job_id = json.loads(reply.stdout)["job"]["job_id"]
    record = [
        o["data"] for o in runtime.jobstore.observations(job_id) if o["record_type"] == "server"
    ]
    assert [(r["name"], r["version"], r["served"]) for r in record] == [
        ("vllm-omni", "0.31.0", True)
    ]

    reply = invoke("generate", "check")
    result = json.loads(reply.output)["result"]
    assert reply.exit_code == 0, reply.output
    assert result["capabilities"] == dict.fromkeys(("text2image", *VIDEO), True)
    assert result["functions"]["transfer"]["backend"] == "openai.video.sync"
    assert result["functions"]["text2image"]["server"]["name"] == "vllm-omni"


def test_config_json_is_read_until_config_yaml_exists(runtime):
    legacy = runtime.home / "config.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps({"settings": {"vlm": {"endpoint": "http://h/v1", "model": MODEL}}})
    )
    assert runtime.config().settings["vlm"]["model"] == MODEL
    before = legacy.read_text()
    runtime.save(runtime.config())
    assert saved(runtime) == {"settings": {"vlm": {"endpoint": "http://h/v1", "model": MODEL}}}
    # config.json stays as it was, and is no longer read.
    assert legacy.read_text() == before
    legacy.write_text(json.dumps({"settings": {}}))
    assert runtime.config().settings["vlm"]["model"] == MODEL
    runtime.config_path.write_text("")
    assert runtime.config() == Config()
    for text in ("settings: [unclosed", "[]", "false"):
        runtime.config_path.write_text(text)
        with pytest.raises(ToolkitError, match="Cannot read"):
            runtime.config()


def test_action_settings(runtime, monkeypatch):
    # An action's own block sits over the tool's; a job restores the action's secret too.
    monkeypatch.setenv("MODEL_KEY", "s3cr3t")
    tool = {"endpoint": "http://h/v1", "model": MODEL, "backend": "openai.video.sync"}
    tool["video_url_mode"] = "reference"
    own = {"backend": "openai.video.async", "api_key": {"env": "MODEL_KEY"}}
    runtime.save(Config(settings={"generate": tool | {"actions": {"predict": own}}}))
    bound = runtime.settings(GENERATE_TOOL, {}, "predict")
    assert (bound.backend, bound.video_url_mode) == ("openai.video.async", "reference")
    assert runtime.settings(GENERATE_TOOL, {}, "transfer").backend == "openai.video.sync"
    snapshot = runtime.snapshot_settings(GENERATE_TOOL, {}, "predict")
    # Rebinding the action before the job runs leaves the job its own key for its endpoint.
    monkeypatch.setenv("OTHER_KEY", "other")
    other = own | {"api_key": {"env": "OTHER_KEY"}}
    runtime.save(Config(settings={"generate": tool | {"actions": {"predict": other}}}))
    restored = runtime.restore_settings(GENERATE_TOOL, snapshot)
    assert restored.api_key.get_secret_value() == "s3cr3t"

    # A job whose secret the file did not set never takes one set later.
    runtime.save(Config(settings={"generate": tool}))
    snapshot = runtime.snapshot_settings(GENERATE_TOOL, {})
    runtime.save(Config(settings={"generate": tool | {"api_key": {"env": "OTHER_KEY"}}}))
    assert runtime.restore_settings(GENERATE_TOOL, snapshot).api_key is None
    # Nor does a job from before the setting was declared, which recorded nothing for it.
    del snapshot["api_key"]
    assert runtime.restore_settings(GENERATE_TOOL, snapshot).api_key is None

    runtime.save(Config(settings={"generate": tool | {"actions": {"typo": own}}}))
    with pytest.raises(ToolkitError, match="Unknown actions in settings.generate"):
        runtime.settings(GENERATE_TOOL, {}, "predict")
    # An action written with nothing under it has no settings of its own.
    runtime.save(
        Config(settings={"generate": tool | {"actions": {"transfer": None, "predict": {}}}})
    )
    assert runtime.action_settings(GENERATE_TOOL) == {}
    assert runtime.settings(GENERATE_TOOL, {}, "transfer").backend == "openai.video.sync"
    # A tool without actions takes no action settings, not even for its unnamed command.
    runtime.save(Config(settings={"vlm": {"actions": {"": {"model": MODEL}}}}))
    with pytest.raises(ToolkitError, match="Unknown actions in settings.vlm"):
        runtime.settings(VLM_TOOL, {})

    # A tool whose own setting is named actions keeps it.
    class Batch(Tool):
        name = "batch"
        Settings = create_model("Batch", actions=(list[str] | None, None))

    runtime.save(Config(settings={"batch": {"actions": ["a", "b"]}}))
    assert runtime.settings(Batch(), {}).actions == ["a", "b"]

    # A secret the file sets to null is restored as null, even where the setting is required.
    class Keyed(Tool):
        name = "keyed"
        Settings = create_model("Keyed", token=(SecretStr | None, ...))

    runtime.save(Config(settings={"keyed": {"token": None}}))
    keyed = Keyed()
    snapshot = runtime.snapshot_settings(keyed, {})
    assert runtime.restore_settings(keyed, snapshot).token is None


def test_a_job_never_pairs_its_endpoint_with_another_servers_key(invoke, monkeypatch, tmp_path):
    # Every read of config.yaml finds generate bound to another server s<n>: its endpoint set for
    # the whole tool, its key, KEY_<n>, for text2image alone. As if cosmos configure ran between any
    # two reads, the job still sends one server its own key.
    for n in range(1, 50):
        monkeypatch.setenv(f"KEY_{n}", f"key-{n}")
    reads = iter(range(1, 50))
    read = Runtime.config

    def rebound(self):
        n = next(reads)
        own = {"text2image": {"api_key": {"env": f"KEY_{n}"}}}
        tool = {"endpoint": f"http://s{n}/v1", "model": MODEL, "actions": own}
        self.save(Config(settings={"generate": tool}))
        return read(self)

    monkeypatch.setattr(Runtime, "config", rebound)
    seen = []

    def serve(request):
        seen.append((request.url.host, request.headers.get("Authorization")))
        return httpx.Response(200, json={"data": [{"b64_json": PNG}]})

    transport = httpx.MockTransport(serve)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: CLIENT(transport=transport, **kw))
    reply = invoke(
        "generate", "text2image", "--prompt", "robot", "--output", str(tmp_path / "a.png")
    )
    assert reply.exit_code == 0, reply.output
    [(host, authorization)] = seen
    n = host.removeprefix("s")
    assert authorization == f"Bearer key-{n}"
    recorded = json.loads(reply.stdout)["job"]["input"]["settings"]
    assert recorded["endpoint"] == f"http://{host}/v1"
    assert recorded["api_key"]["$cosmos_secret"]["reference"] == {"env": f"KEY_{n}"}


def test_an_endpoint_override_keeps_the_files_key_on_its_origin(runtime, monkeypatch):
    monkeypatch.setenv("MODEL_KEY", "s3cr3t")
    binding = {"endpoint": "https://h/v1", "model": MODEL, "api_key": {"env": "MODEL_KEY"}}
    runtime.save(Config(settings={"generate": binding}))

    def key(overrides):
        return runtime.settings(GENERATE_TOOL, overrides).api_key

    # The same origin keeps the key: another path, or the scheme's default port written out.
    for endpoint in ("https://h/v1/videos/sync", "https://H:443/other"):
        assert key({"endpoint": endpoint}).get_secret_value() == "s3cr3t"
    # Another scheme, host or port is refused.
    for endpoint, origin in (
        ("http://h/v1", "http://h"),
        ("https://other.example/v1", "https://other.example"),
        ("https://h:8443/v1", "https://h:8443"),
    ):
        with pytest.raises(ToolkitError, match=f"is for https://h, not {origin}:") as refused:
            key({"endpoint": endpoint})
        assert refused.value.code == "configuration" and "s3cr3t" not in str(refused.value)
    # COSMOS_GENERATE_ENDPOINT overrides the file as the flag does.
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "https://other.example/v1")
    with pytest.raises(ToolkitError, match="set COSMOS_GENERATE_API_KEY for this call"):
        key({})
    # A key the call sets itself goes where the call names; an empty one sends none.
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "own")
    assert key({}).get_secret_value() == "own"
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "")
    assert not key({})
    monkeypatch.delenv("COSMOS_GENERATE_API_KEY")
    # A key with no endpoint beside it has no origin to match.
    runtime.save(Config(settings={"generate": {"model": MODEL, "api_key": {"env": "MODEL_KEY"}}}))
    with pytest.raises(ToolkitError, match="has no endpoint beside it"):
        key({})
    # A binding without a key, as configure writes without --api-key-env, has none to keep.
    runtime.save(Config(settings={"generate": binding | {"api_key": None}}))
    assert key({}) is None


def test_one_server_keeps_the_key_however_the_file_writes_it(runtime, monkeypatch):
    monkeypatch.setenv("MODEL_KEY", "s3cr3t")

    def key(bound, endpoint):
        binding = {"endpoint": bound, "model": MODEL, "api_key": {"env": "MODEL_KEY"}}
        runtime.save(Config(settings={"generate": binding}))
        return runtime.settings(GENERATE_TOOL, {"endpoint": endpoint}).api_key

    # The file's endpoint is validated as the flag's is. configure stores [FE80::1] and 127.1
    # as given, and the flag's copy of them is normalized.
    for bound, endpoint in (
        ("HTTPS://H:443/v1", "https://h/v1"),
        ("https://[0:0:0:0:0:0:0:1]/v1", "https://[::1]/other"),
        ("http://[FE80::1]:8000/v1", "http://[FE80::1]:8000/v1"),
        ("http://127.1:8000/v1", "http://127.1:8000/v1"),
    ):
        assert key(bound, endpoint).get_secret_value() == "s3cr3t"
    # An endpoint no call could use has no origin, so the key is not sent. A call with its own
    # key does not read that endpoint.
    with pytest.raises(ToolkitError, match="so it is not sent to https://h:"):
        key("https://xn--/v1", "https://h/v1")
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "own")
    assert key("https://xn--/v1", "https://h/v1").get_secret_value() == "own"


def test_a_refused_override_sends_nothing(invoke, monkeypatch, runtime, tmp_path):
    monkeypatch.setenv("MODEL_KEY", "s3cr3t")
    binding = {"endpoint": "http://s1/v1", "model": MODEL, "api_key": {"env": "MODEL_KEY"}}
    runtime.save(Config(settings={"generate": {"actions": {"text2image": binding}}}))
    seen = []

    def serve(request):
        seen.append((request.url.host, request.headers.get("Authorization")))
        return httpx.Response(200, json={"data": [{"b64_json": PNG}]})

    transport = httpx.MockTransport(serve)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: CLIENT(transport=transport, **kw))

    def call(name, *flags):
        output = str(tmp_path / name)
        return invoke("generate", "text2image", "--prompt", "robot", "--output", output, *flags)

    reply = call("a.png", "--endpoint", "http://s2/v1")
    assert reply.exit_code == 3, reply.output
    message = json.loads(reply.stdout)["error"]["message"]
    assert message.startswith("The api_key in config.yaml is for http://s1, not http://s2:")
    # COSMOS_GENERATE_ENDPOINT is refused as the flag is.
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "http://s2/v1")
    by_env = call("e.png")
    monkeypatch.delenv("COSMOS_GENERATE_ENDPOINT")
    assert by_env.exit_code == 3, by_env.output
    assert json.loads(by_env.stdout)["error"]["message"] == message
    check = invoke("generate", "text2image", "--check", "--endpoint", "http://s2/v1")
    assert check.exit_code == 3, check.output
    [blocker] = json.loads(check.stdout)["result"]["blockers"]
    assert blocker["code"] == "configuration" and blocker["message"] == message
    # Nothing was sent or recorded, and no output holds the key.
    assert seen == [] and not runtime.jobstore.list()
    assert "s3cr3t" not in reply.output + by_env.output + check.output
    # The bound endpoint, or another the call gives its own key, is called as before.
    assert call("b.png").exit_code == 0
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "own")
    assert call("c.png", "--endpoint", "http://s2/v1").exit_code == 0
    assert seen == [("s1", "Bearer s3cr3t"), ("s2", "Bearer own")]


def test_a_route_list_never_takes_an_action_from_another_server(invoke, monkeypatch, runtime):
    # vLLM-Omni lists every media route whatever model it serves. An edit model's base URL
    # binds image-edit and leaves the actions Cosmos3 runs where they are.
    mock(monkeypatch, OMNI)
    configure(invoke, "http://h:8001/v1")
    edit = OMNI | {"/v1/models": listing("Qwen/Qwen-Image-Edit", max_model_len=None)}
    mock(monkeypatch, edit)
    code, out = configure(invoke, "http://h:8002/v1")
    assert code == 0, out
    assert out["result"]["configured"] == {"generate": {"image-edit": "openai.images.edits"}}
    stays = "stays at http://h:8001/v1; pass its full route URL to bind it here"
    assert out["result"]["skipped"]["predict"] == f"predict {stays}"

    # In the other order, Cosmos3 takes the actions it runs; an action's other settings stay.
    runtime.config_path.unlink()
    configure(invoke, "http://h:8002/v1")
    config = runtime.config()
    config.settings["generate"]["actions"]["predict"]["video_url_mode"] = "reference"
    runtime.save(config)
    mock(monkeypatch, OMNI)
    configure(invoke, "http://h:8001/v1")
    actions = saved(runtime)["settings"]["generate"]["actions"]
    where = {action: binding["endpoint"] for action, binding in actions.items()}
    cosmos3 = dict.fromkeys(("text2image", *VIDEO), "http://h:8001/v1")
    assert where == cosmos3 | {"image-edit": "http://h:8002/v1"}
    assert actions["predict"]["video_url_mode"] == "reference"

    # A Cosmos3 binding for every action yields image-edit, which Cosmos3 cannot run.
    shared = {"endpoint": "http://h:8001/v1", "model": MODEL, "backend": "openai.video.sync"}
    runtime.save(Config(settings={"generate": shared}))
    mock(monkeypatch, edit)
    code, out = configure(invoke, "http://h:8002/v1")
    assert out["result"]["configured"] == {"generate": {"image-edit": "openai.images.edits"}}


def test_naming_without_a_route_list_and_by_owned_by(invoke, monkeypatch):
    # Without /openapi.json, the route URL given names the server.
    mock(monkeypatch, {k: v for k, v in OMNI.items() if k != "/openapi.json"})
    code, out = configure(invoke, "http://h:8001/v1/images/generations")
    assert (code, out["result"]["server"]["name"]) == (0, "vllm-omni")
    # Any other server is named by its models' owned_by.
    mock(monkeypatch, VLLM | {"/v1/models": listing(MODEL, owner="sglang")})
    code, out = configure(invoke, "http://h:8003/v1")
    assert (out["result"]["server"]["name"], out["result"]["configured"]) == (
        "sglang",
        {"vlm": "openai"},
    )


def test_endpoint_is_the_only_url_flag(invoke):
    # --endpoint names a server everywhere; there is no --base-url.
    for args in (
        ("configure",),
        ("vlm", "execute", "--check"),
        ("generate", "text2image", "--check"),
    ):
        reply = invoke(*args, "--base-url", "http://h:8000/v1")
        assert reply.exit_code == 2 and "--base-url" in reply.output, (args, reply.output)
