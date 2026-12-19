# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Source-qualified Edge T2V guidance stays optional, offline and mode-specific."""

import json
from email import policy
from email.parser import BytesParser

import httpx
import pytest

from cosmos_toolkit import ToolkitError, tool_discovery
from cosmos_toolkit.builtins import builtin_tools
from cosmos_toolkit.runtime import Config, Runtime
from cosmos_toolkit.tool_discovery import discover_resources

GENERATE_TOOL = builtin_tools()["generate"]
T2V = "profile.vllm-omni.edge.text2video"
I2V = "profile.vllm-omni.edge.image2video"
MODEL = "nvidia/Cosmos3-Edge"
ENDPOINT = "https://model.example/v1"


def save_bindings(runtime, model=MODEL):
    binding = {
        "endpoint": ENDPOINT,
        "model": model,
        "backend": "openai.video.sync",
        "api_key": {"file": "/missing/secret"},
    }
    runtime.save(
        Config(
            settings={
                "generate": {
                    "actions": {name: dict(binding) for name in ("predict", "image2video")}
                }
            },
            servers={ENDPOINT: {"name": "vllm-omni"}},
        )
    )


@pytest.mark.parametrize(
    "model", ["Cosmos3-Edge", "nvidia/Cosmos3-Edge", "nvidia/Cosmos3-Edge-FP8"]
)
def test_edge_profiles_match_each_action_offline_without_applying_settings(
    runtime, invoke, monkeypatch, model
):
    save_bindings(runtime, model)
    before = runtime.config_path.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Profile matching must not resolve secrets, load assets or execute")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    monkeypatch.setattr(tool_discovery, "files", forbidden)
    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "request", forbidden)
    for action, expected in (("predict", T2V), ("image2video", I2V)):
        response = invoke("generate", "guide", "--action", action, "--deployment")
        assert response.exit_code == 0, response.output
        section = json.loads(response.stdout)["result"]["model_backend"]
        match = section["deployments"][0]["profile_match"]
        assert match["status"] == "matched"
        assert match["ids"] == [expected]
        summaries = {entry["id"]: entry for entry in section["profiles"]}
        assert all("content" not in entry for entry in summaries.values())
        assert (I2V if action == "predict" else T2V) not in summaries
        if action == "predict":
            assert "49" in summaries[T2V]["summary"]
            assert "50-150" in summaries[T2V]["summary"]
    assert runtime.config_path.read_bytes() == before
    assert not (runtime.home / "jobs.sqlite3").exists()


@pytest.mark.parametrize("action", ["image2video", "text2image", "transfer", "image-edit"])
def test_t2v_profile_is_not_offered_for_other_actions(action):
    result = discover_resources(GENERATE_TOOL, action=action)
    assert T2V not in {entry["id"] for entry in result["model_backend"]["profiles"]}
    with pytest.raises(ToolkitError) as exc:
        discover_resources(GENERATE_TOOL, action=action, resource_id=T2V)
    assert exc.value.code == "not_found"


def test_edge_t2v_retrieval_preserves_provenance_and_frame_conflict_without_config(runtime):
    resource = discover_resources(GENERATE_TOOL, action="predict", resource_id=T2V)["resource"]
    content = resource["content"]
    assert content["status"] == "documented-upstream-example"
    assert content["modes"] == {"predict": "text2video"}
    assert content["required_inputs"] == {"predict": ["prompt"]}
    assert content["omit_inputs"] == ["video"]
    assert all(
        "4f62d6809d8082040aa79d18c8d44f3bab3e833b" in source for source in content["sources"][:3]
    )
    assert "9a55df1413b0ca2a95cc5175476fd3dee64a3d67" in content["sources"][3]
    caveats = " ".join(content["caveats"])
    assert all(value in caveats for value in ("49", "50-150", "189", "not locally validated"))
    assert "benchmark sampler" in caveats
    assert not runtime.home.exists()


def test_selected_t2v_fragment_reaches_wire_but_is_not_an_automatic_default(
    runtime, invoke, monkeypatch
):
    runtime.save(
        Config(
            settings={
                "generate": {"endpoint": ENDPOINT, "model": MODEL, "backend": "openai.video.sync"}
            }
        )
    )
    content = discover_resources(GENERATE_TOOL, resource_id=T2V)["resource"]["content"]
    prompt = "A robotic arm wipes a dirty plate."
    expected = {
        "prompt": prompt,
        "model": MODEL,
        "size": "832x480",
        "num_frames": "49",
        "fps": "24",
        "num_inference_steps": "35",
        "guidance_scale": "5.0",
        "flow_shift": "3.0",
        "seed": "42",
        "extra_params": json.dumps({"max_sequence_length": 4096}),
    }
    requests = []

    def serve(request):
        assert request.method == "POST"
        assert str(request.url) == ENDPOINT + "/videos/sync"
        header = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
        parts = BytesParser(policy=policy.default).parsebytes(header + request.content)
        fields = {
            part.get_param("name", header="Content-Disposition"): part.get_payload(
                decode=True
            ).decode()
            for part in parts.iter_parts()
        }
        assert fields == (expected if not requests else {"prompt": prompt, "model": MODEL})
        requests.append(request)
        return httpx.Response(
            200, content=b"\0\0\0\x18ftypisom", headers={"Content-Type": "video/mp4"}
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    inputs = {"prompt": prompt, **content["recommended_inputs"]}
    selected = invoke("generate", "predict", "--json", json.dumps(inputs))
    assert selected.exit_code == 0, selected.output
    unselected = invoke("generate", "predict", "--prompt", prompt)
    assert unselected.exit_code == 0, unselected.output
    assert len(requests) == 2
