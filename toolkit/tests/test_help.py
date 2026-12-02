# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the real help package through discovery and the common CLI boundary."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def help_plugin(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples/help/src"
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", str(root))


def result(response):
    assert response.exit_code == 0, response.output
    return json.loads(response.stdout)["result"]


def test_help_startup_and_schema(help_plugin, invoke):
    metadata = result(invoke("--describe"))
    assert any(tool["name"] == "help" for tool in metadata["tools"])
    guide = result(invoke("help"))
    assert guide["topic"] == "overview"
    schema = result(invoke("plugin", "schema", "--tool", "help"))
    topics = schema["actions"][""]["input_schema"]["properties"]["topic"]["enum"]
    assert set(topics) == set(guide["topics"])


@pytest.mark.parametrize(
    "topic", ["overview", "harness", "recipes", "models", "plugins", "troubleshooting"]
)
def test_help_topics_and_invocation_protocol(help_plugin, invoke, topic):
    direct = result(invoke("help", "--topic", topic))
    envelope = {"tool": "help", "inputs": {"topic": topic}}
    wrapped = result(invoke("plugin", "invoke", "--json", json.dumps(envelope)))
    assert wrapped["result"] == direct
    assert direct["steps"]
    assert direct["title"] == direct["topics"][topic]


def test_help_examples_are_executable(help_plugin, invoke):
    # These examples only inspect local state or the local catalog; no installation/network.
    for topic in result(invoke("help"))["topics"]:
        guide = result(invoke("help", "--topic", topic))
        for command in guide["commands"]:
            assert command["argv"][0] == "cosmos"
            result(invoke(*command["argv"][1:]))


def test_help_rejects_unknown_topic(help_plugin, invoke):
    response = invoke("help", "--topic", "imaginary")
    assert response.exit_code == 2
    assert json.loads(response.stdout)["error"]["code"] == "invalid_input"


def test_help_respects_plugin_disable(help_plugin, invoke):
    result(invoke("plugin", "disable", "--name", "help"))
    response = invoke("help")
    assert response.exit_code == 3
    assert json.loads(response.stdout)["error"]["code"] == "disabled"
    result(invoke("plugin", "enable", "--name", "help"))
    assert result(invoke("help"))["topic"] == "overview"
