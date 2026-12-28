# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the real guide package through discovery and the common CLI boundary."""

import json
import sys
from pathlib import Path

import pytest

from cosmos_toolkit import discovery, execution


@pytest.fixture
def guide_plugin(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples/guide/src"
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", str(root))
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.delitem(sys.modules, "cosmos_guide", raising=False)
    yield
    sys.modules.pop("cosmos_guide", None)


def result(response):
    assert response.exit_code == 0, response.output
    return json.loads(response.stdout)["result"]


def test_guide_startup_and_schema(guide_plugin, invoke):
    metadata = result(invoke("--describe"))
    assert any(tool["name"] == "guide" for tool in metadata["tools"])
    guide = result(invoke("guide"))
    assert guide["topic"] == "overview"
    schema = result(invoke("plugin", "schema", "--tool", "guide"))
    topics = schema["actions"][""]["input_schema"]["properties"]["topic"]["enum"]
    assert set(topics) == set(guide["topics"])


def test_guide_retry_reuses_a_job_created_before_the_upgrade(
    guide_plugin, runtime, invoke, monkeypatch
):
    tool = discovery.resolve(runtime, "guide")
    job, _ = runtime.jobstore.create(
        "guide",
        {
            "tool": "guide",
            "action": "",
            "inputs": {"topic": "overview"},
            "settings": {},
            "definition": execution.action_signature(tool.commands()[""]),
        },
        key="original",
        timeout=tool.default_timeout,
    )
    saved_result = {"topic": "overview"}
    runtime.jobstore.finish(job.job_id, job.attempt, "completed", result=saved_result)

    args = ("--idempotency-key", "original")
    response = invoke("guide", "--topic", "overview", *args)
    assert result(response) == saved_result
    assert json.loads(response.stdout)["job"]["job_id"] == job.job_id

    changed_input = invoke("guide", "--topic", "harness", *args)
    monkeypatch.setattr(execution, "action_signature", lambda action: "different-definition")
    changed_definition = invoke("guide", "--topic", "overview", *args)
    for response in (changed_input, changed_definition):
        assert response.exit_code == 2
        assert "Idempotency key has different input/settings" in response.output
    assert len(runtime.jobstore.list()) == 1


@pytest.mark.parametrize(
    "topic", ["overview", "harness", "recipes", "models", "plugins", "troubleshooting"]
)
def test_guide_topics_and_invocation_protocol(guide_plugin, invoke, topic):
    direct = result(invoke("guide", "--topic", topic))
    structured = result(invoke("guide", "--json", json.dumps({"topic": topic})))
    assert structured == direct
    assert direct["steps"]
    assert direct["title"] == direct["topics"][topic]


def test_troubleshooting_exit_codes(guide_plugin, invoke):
    steps = result(invoke("guide", "--topic", "troubleshooting"))["steps"]
    assert "3 configuration/contract/conflict/invalid catalog" in steps[0]
    assert all(label in steps[0] for label in ("6 backend_error", "7 capacity", "9 timeout"))


def test_guide_examples_are_executable(guide_plugin, invoke):
    # These examples only inspect local state or the local catalog; no installation/network.
    for topic in result(invoke("guide"))["topics"]:
        guide = result(invoke("guide", "--topic", topic))
        for command in guide["commands"]:
            assert command["argv"][0] == "cosmos"
            result(invoke(*command["argv"][1:]))


def test_guide_rejects_unknown_topic(guide_plugin, invoke):
    response = invoke("guide", "--topic", "imaginary")
    assert response.exit_code == 2
    assert json.loads(response.stdout)["error"]["code"] == "invalid_input"


def test_human_guide_preserves_guidance_and_nested_lists(guide_plugin, invoke):
    guide = result(invoke("guide", "--topic", "harness"))
    response = invoke("guide", "--human", "--json", '{"topic":"harness"}')
    assert response.exit_code == 0, response.output
    assert f"title: {guide['title']}" in response.stdout
    for step in guide["steps"]:
        assert f"  - {step}" in response.stdout
    assert "commands:\n  - purpose:" in response.stdout
    assert "argv:\n      - cosmos" in response.stdout


def test_guide_respects_plugin_disable(guide_plugin, invoke):
    result(invoke("plugin", "disable", "--name", "guide"))
    response = invoke("guide")
    assert response.exit_code == 3
    assert json.loads(response.stdout)["error"]["code"] == "disabled"
    result(invoke("plugin", "enable", "--name", "guide"))
    assert result(invoke("guide"))["topic"] == "overview"
