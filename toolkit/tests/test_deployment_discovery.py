# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Deployment matching is explicit, offline, credential-free and action-specific."""

import json
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import Applicability, Empty, Resource, Tool, ToolkitError
from cosmos_toolkit.builtins import builtin_tools
from cosmos_toolkit.deployment_discovery import (
    deployment_matches,
    match_profiles,
    validate_applicability,
)
from cosmos_toolkit.runtime import Config, Runtime
from cosmos_toolkit.tool_discovery import discover_resources

GENERATE_TOOL = builtin_tools()["generate"]
MODEL = "nvidia/Cosmos3-Edge"
ENDPOINT = "http://localhost:8001/v1"
EXPECTED_PROFILE_IDS = (
    "profile.vllm-omni.nano-super.video",
    "profile.vllm-omni.nano-super.text2image",
    "profile.vllm-omni.edge.text2video",
    "profile.vllm-omni.edge.image2video",
    "profile.sglang.nano-super.video",
    "profile.sglang.nano-super.text2image",
    "profile.sglang.super-4step.image2video",
    "profile.trtllm.nano-super.text2image",
    "profile.trtllm.edge.text2image",
)


def profile(**kwargs):
    return Resource(
        summary="Documented profile",
        kind="profile",
        actions=("image2video",),
        applicability=Applicability(
            models=kwargs.pop("models", (MODEL, "nvidia/Cosmos3-Edge-FP8")),
            engines=kwargs.pop("engines", ("vllm-omni",)),
            backends=kwargs.pop("backends", ("openai.video.sync",)),
            **kwargs,
        ),
        content={"settings": {"size": "480", "num_frames": 121}},
    )


def identity(**overrides):
    return {
        "model": MODEL,
        "engine": "vllm-omni",
        "backend": "openai.video.sync",
        "version": "0.31.0",
    } | overrides


def test_match_requires_engine_not_just_an_openai_compatible_route():
    profiles = {"edge": profile()}
    matched = match_profiles(profiles, identity(), "image2video")
    assert matched["status"] == "matched"
    assert matched["ids"] == ["edge"]
    assert set(matched["matches"][0]["basis"]) == {"model", "engine", "backend"}
    partial = match_profiles(profiles, identity(engine=None), "image2video")
    assert partial["status"] == "partial"
    assert partial["ids"] == []
    assert partial["candidates"][0]["missing"] == ["engine"]
    assert match_profiles(profiles, identity(engine="sglang"), "image2video")["status"] == "none"


@pytest.mark.parametrize(
    ("model", "status"),
    [
        (MODEL, "matched"),
        ("nvidia/Cosmos3-Edge-FP8", "matched"),
        ("Cosmos3-Edge", "none"),
        ("somebody/Cosmos3-Edge", "none"),
        ("nvidia/Cosmos3-Edge-Policy-DROID", "none"),
        (None, "partial"),
    ],
)
def test_model_aliases_are_explicit_not_fuzzy(model, status):
    assert (
        match_profiles({"edge": profile()}, identity(model=model), "image2video")["status"]
        == status
    )


def test_action_and_version_qualifications():
    profiles = {"edge": profile(versions=">=0.31,<0.32")}
    assert match_profiles(profiles, identity(), "image2video")["status"] == "matched"
    assert match_profiles(profiles, identity(), "predict")["status"] == "none"
    for version in (None, "custom-build"):
        result = match_profiles(profiles, identity(version=version), "image2video")
        assert result["status"] == "partial"
        assert result["candidates"][0]["missing"] == ["version"]
    assert match_profiles(profiles, identity(version="0.32.0"), "image2video")["status"] == "none"


def test_multiple_exact_profiles_are_ambiguous_not_silently_selected():
    result = match_profiles({"first": profile(), "second": profile()}, identity(), "image2video")
    assert result["status"] == "ambiguous"
    assert result["ids"] == ["first", "second"]


@pytest.mark.parametrize(
    "resource",
    [
        Resource(summary="Missing identity", kind="profile", content="x"),
        Resource(summary="Invalid identity", applicability={"models": [MODEL]}),
        profile(models=[MODEL]),
        profile(models=("",)),
        profile(versions="not a version range"),
    ],
)
def test_invalid_profile_metadata_is_a_structured_contract_error(resource):
    with pytest.raises(ToolkitError) as exc:
        validate_applicability(resource)
    assert exc.value.code == "plugin_contract"


def save_binding(runtime, **settings):
    config = Config(
        settings={
            "generate": {
                "actions": {
                    "image2video": {
                        "endpoint": ENDPOINT,
                        "model": MODEL,
                        "backend": "openai.video.sync",
                        **settings,
                    }
                }
            }
        },
        servers={
            ENDPOINT: {
                "name": "vllm-omni",
                "version": "0.31.0",
                "models": {MODEL: {}},
            }
        },
    )
    runtime.save(config)
    return config


def test_saved_binding_match_never_reads_credentials_network_jobs_or_assets(
    runtime, monkeypatch, invoke
):
    save_binding(runtime, api_key={"file": "/missing/secret-file"})

    def forbidden(*args, **kwargs):
        raise AssertionError("Identity matching must not perform inference setup or I/O")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "request", forbidden)
    response = invoke("generate", "guide", "--action", "image2video", "--deployment")
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)["result"]
    section = result["model_backend"]
    match = section["deployments"][0]
    assert match["model"] == MODEL
    assert match["engine"] == "vllm-omni"
    assert match["version"] == "0.31.0"
    assert match["live_verified"] is False
    assert match["profile_match"]["status"] == "matched"
    assert match["profile_match"]["ids"]
    assert all("content" not in entry for entry in section["profiles"])
    assert "secret-file" not in response.stdout
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_each_action_uses_its_own_binding_and_no_model_is_assumed(runtime):
    config = save_binding(runtime)
    config.settings["generate"]["actions"]["predict"] = {
        "endpoint": "http://other/v1",
        "model": "other/model",
        "backend": "openai.video.sync",
    }
    runtime.save(config)
    result = discover_resources(GENERATE_TOOL, runtime=runtime, deployment=True)
    deployments = {entry["action"]: entry for entry in result["model_backend"]["deployments"]}
    assert deployments["image2video"]["profile_match"]["status"] == "matched"
    assert deployments["predict"]["profile_match"]["status"] == "none"
    assert deployments["predict"]["engine"] is None
    assert deployments["text2image"]["model"] is None
    assert deployments["text2image"]["profile_match"]["status"] != "matched"


@pytest.mark.parametrize(
    ("endpoint", "reported_endpoint"),
    [("http://unknown/v1", "http://unknown/v1"), (f"{ENDPOINT}?tenant=private-tenant", ENDPOINT)],
)
def test_environment_endpoint_change_does_not_reuse_old_engine(
    runtime, monkeypatch, invoke, endpoint, reported_endpoint
):
    save_binding(runtime)
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", endpoint)
    response = invoke("generate", "guide", "--action", "image2video", "--deployment")
    assert response.exit_code == 0, response.output
    [deployment] = json.loads(response.stdout)["result"]["model_backend"]["deployments"]
    assert deployment["engine"] is None
    assert deployment["version"] is None
    assert deployment["endpoint"] == reported_endpoint
    assert deployment["profile_match"]["status"] == "partial"
    assert "private-tenant" not in response.stdout


@pytest.mark.parametrize("engine", ["vllm-omni", "vllm"])
def test_generic_version_cannot_satisfy_omni_version_constraint(runtime, engine):
    config = save_binding(runtime)
    config.servers[ENDPOINT]["name"] = engine
    runtime.save(config)
    profiles = {"versioned": profile(engines=(engine,), versions=">=0.31,<0.32")}

    [deployment] = deployment_matches(runtime, GENERATE_TOOL, profiles, "image2video")
    assert deployment["engine"] == engine and deployment["version"] == "0.31.0"
    match = deployment["profile_match"]
    if engine == "vllm-omni":
        assert match["status"] == "partial" and match["ids"] == []
        assert match["candidates"][0]["missing"] == ["version"]
    else:
        assert match["status"] == "matched" and match["ids"] == ["versioned"]


@pytest.mark.parametrize("model", ["/models/checkpoint", ["/models/checkpoint"]])
def test_path_model_identity_is_serializable_and_other_types_are_invalid(
    invoke, runtime, monkeypatch, model
):
    class LocalSettings(Empty):
        model: Path | list[str]

    class LocalTool(Tool):
        name = "local-tool"
        summary = "Tool with a local model"
        Settings = LocalSettings
        resources = {
            "local": Resource(
                summary="Local checkpoint",
                kind="profile",
                applicability=Applicability(models=("/models/checkpoint",)),
                content="Local example",
            )
        }

    tool = LocalTool()
    monkeypatch.setattr("cosmos_toolkit.cli.builtin_tools", lambda: {"local-tool": tool})
    monkeypatch.setattr("cosmos_toolkit.cli.resolve", lambda runtime, name: tool)
    runtime.save(Config(settings={"local-tool": {"model": model}}))

    response = invoke("local-tool", "guide", "--deployment")
    assert response.exit_code == 0, response.output
    [deployment] = json.loads(response.stdout)["result"]["model_backend"]["deployments"]
    if isinstance(model, str):
        assert deployment["model"] == model
        assert deployment["profile_match"]["ids"] == ["local"]
        assert "invalid_identity_fields" not in deployment
    else:
        assert deployment["model"] is None
        assert deployment["invalid_identity_fields"] == ["model"]
        assert deployment["profile_match"]["status"] == "partial"


@pytest.mark.parametrize(
    ("saved_models", "query", "expected_model"),
    [
        ({MODEL: {}}, "", MODEL),
        ({}, "", None),
        ({MODEL: {}, "other/model": {}}, "", None),
        ({MODEL: {}}, "?tenant=private-tenant", None),
    ],
)
def test_generate_nim_uses_only_a_sole_saved_server_model(
    runtime, monkeypatch, invoke, saved_models, query, expected_model
):
    config = save_binding(runtime, backend="nim", endpoint=ENDPOINT + query)
    config.servers[ENDPOINT] = {"name": "nim", "models": saved_models}
    runtime.save(config)
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "ignored-model-override")

    response = invoke("generate", "guide", "--action", "image2video", "--deployment")
    assert response.exit_code == 0, response.output
    [deployment] = json.loads(response.stdout)["result"]["model_backend"]["deployments"]
    assert deployment["model"] == expected_model
    assert deployment["engine"] == (None if query else "nim")
    assert "ignored-model-override" not in response.stdout
    assert "private-tenant" not in response.stdout


def test_missing_openai_model_is_not_inferred_from_an_old_server_listing(runtime):
    save_binding(runtime, model=None)
    result = discover_resources(
        GENERATE_TOOL, action="image2video", runtime=runtime, deployment=True
    )
    deployment = result["model_backend"]["deployments"][0]
    assert deployment["model"] is None
    assert deployment["profile_match"]["status"] == "partial"


def test_invalid_identity_and_url_secrets_are_not_echoed(runtime, invoke):
    endpoint = "http://user:password@localhost:8001/v1?token=private#secret"
    save_binding(runtime, endpoint=endpoint)
    response = invoke("generate", "guide", "--action", "image2video", "--deployment")
    assert response.exit_code == 0, response.output
    assert all(value not in response.stdout for value in ("password", "private", "#secret"))
    save_binding(runtime, endpoint="invalid-endpoint-with-secret")
    response = invoke("generate", "guide", "--action", "image2video", "--deployment")
    assert response.exit_code == 0, response.output
    assert "invalid-endpoint-with-secret" not in response.stdout
    deployment = json.loads(response.stdout)["result"]["model_backend"]["deployments"][0]
    assert deployment["invalid_identity_fields"] == ["endpoint"]
    assert deployment["profile_match"]["status"] == "partial"


def test_unconfigured_discovery_and_invalid_config_do_not_break_offline_catalog(runtime, invoke):
    runtime.home.mkdir()
    runtime.config_path.write_text("settings: [invalid")
    response = invoke("generate", "guide")
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)["result"]
    profiles = result["model_backend"]["profiles"]
    assert sorted(entry["id"] for entry in profiles) == sorted(EXPECTED_PROFILE_IDS)
    assert result["model_backend"]["deployments"] == []
    assert all("content" not in entry for entry in result["model_backend"]["profiles"])
    assert invoke("generate", "guide", "--deployment").exit_code == 3


@pytest.mark.parametrize("resource_id", EXPECTED_PROFILE_IDS)
def test_profile_retrieval_and_export_keep_caveats_once(resource_id, runtime, tmp_path):
    result = discover_resources(GENERATE_TOOL, resource_id=resource_id)
    resource = result["resource"]
    caveats = resource["content"]["caveats"]
    assert len(caveats) >= 3 and len(caveats) == len(set(caveats))
    assert not set(caveats).intersection(resource["notes"])
    assert resource["applies_to"]
    assert "model_backend" not in result
    exported = discover_resources(
        GENERATE_TOOL, resource_id=resource_id, output_dir=tmp_path / "profile"
    )
    paths = {entry["id"]: Path(entry["path"]) for entry in exported["resource"]["files"]}
    assert json.loads(paths[resource_id].read_bytes())["caveats"] == caveats
    assert not runtime.home.exists()


def test_empty_plugin_still_has_successful_deployment_discovery(runtime):
    class Bare(Tool):
        name = "bare"
        summary = "Tool without extra resources"

    result = discover_resources(Bare(), runtime=runtime, deployment=True)
    assert result["available"] is False
    assert result["resources"] == []
    assert result["model_backend"]["profiles"] == []
    assert result["model_backend"]["deployments"][0]["profile_match"]["status"] == "none"


@pytest.mark.parametrize("resource_id", EXPECTED_PROFILE_IDS)
def test_profile_fragments_are_valid_action_inputs_not_whole_requests(resource_id):
    resource = GENERATE_TOOL.resources[resource_id]
    content = resource.content
    assert content["sources"]
    assert content["caveats"]
    assert set(content["modes"]) == set(resource.actions)
    for action in resource.actions:
        fields = {"prompt": "A task-specific prompt.", **content["recommended_inputs"]}
        if action == "image2video":
            fields["image"] = "reference.jpg"
        parsed = GENERATE_TOOL.actions[action].Input.model_validate(fields)
        assert parsed.prompt == fields["prompt"]
        assert not set(content["omit_inputs"]) & fields.keys()


def test_edge_profile_supplies_its_own_shape_and_not_the_scene_metadata(runtime):
    config = save_binding(runtime)
    actions = config.settings["generate"]["actions"]
    actions["predict"] = dict(actions["image2video"])
    runtime.save(config)
    result = discover_resources(
        GENERATE_TOOL, action="image2video", runtime=runtime, deployment=True
    )
    ids = result["model_backend"]["deployments"][0]["profile_match"]["ids"]
    assert len(ids) == 1
    profile = discover_resources(GENERATE_TOOL, resource_id=ids[0])["resource"]["content"]
    assert profile["recommended_inputs"]["size"] == "832x480"
    assert profile["recommended_inputs"]["num_frames"] == 121
    assert profile["recommended_inputs"]["fps"] == 24
    assert profile["recommended_inputs"]["num_inference_steps"] == 20
    assert profile["recommended_inputs"]["guidance_scale"] == 5.0
    assert profile["recommended_inputs"]["flow_shift"] == 8.0
    assert profile["modes"] == {"image2video": "image2video"}
    predict = discover_resources(GENERATE_TOOL, action="predict", runtime=runtime, deployment=True)
    match = predict["model_backend"]["deployments"][0]["profile_match"]
    assert match["status"] == "matched"
    assert match["ids"] == ["profile.vllm-omni.edge.text2video"]
