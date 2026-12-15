# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Registered tools always use named commands, including single-operation plugins."""

import asyncio
import json
import sys

import pytest

from cosmos_toolkit import Action, Empty, Resource, Tool, ToolkitError, discovery, runner
from cosmos_toolkit.dispatch import describe, execute
from cosmos_toolkit.execution import action_signature
from cosmos_toolkit.runtime import Config, Runtime
from cosmos_toolkit.tool_discovery import discover_resources


@pytest.mark.parametrize(
    ("tool", "operation"),
    [("vlm", "infer"), ("generate", "predict"), ("plugin", "list"), ("echo", "run")],
)
def test_every_registered_tool_has_standard_command_help(disk, invoke, tool, operation):
    help_result = invoke(tool, "--help")
    assert help_result.exit_code == 0, help_result.output
    assert "COMMAND [ARGS]..." in help_result.output
    for name in ("discover", "check", "probe", operation):
        assert name in help_result.output
        response = invoke(tool, name, "--help")
        assert response.exit_code == 0, response.output
    index = invoke(tool, "discover")
    assert index.exit_code == 0, index.output
    assert json.loads(index.stdout)["result"]["tool"] == tool


@pytest.mark.parametrize(
    "arguments",
    [
        ("vlm", "--prompt", "do not submit"),
        ("echo", "--text", "do not submit"),
        ("vlm", "--check"),
        ("generate", "--check"),
        ("plugin", "--check"),
        ("vlm", "--probe", "discover"),
        ("generate", "--probe", "discover"),
    ],
)
def test_flat_options_are_rejected_before_settings_or_execution(
    disk, invoke, monkeypatch, arguments
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid grammar must not resolve settings or create a job")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    response = invoke(*arguments)
    assert response.exit_code == 2, response.output
    payload = json.loads(response.stdout)
    assert payload["error"]["code"] == "invalid_input"
    assert "job" not in payload


def test_vlm_schema_and_help_agree_on_infer(invoke):
    response = invoke("plugin", "schema", "--tool", "vlm", "--action", "infer")
    assert response.exit_code == 0, response.output
    actions = json.loads(response.stdout)["result"]["actions"]
    assert set(actions) == {"infer"}
    assert "prompt" in actions["infer"]["input_schema"]["properties"]
    assert "--prompt" not in invoke("vlm", "--help").output
    assert "--prompt" in invoke("vlm", "infer", "--help").output


def test_default_plugin_command_matches_schema_settings_and_python_calls(disk, runtime, invoke):
    tool = discovery.resolve(runtime, "echo")
    assert set(describe(tool)["actions"]) == {"run"}
    assert set(describe(tool, "")["actions"]) == {"run"}
    runtime.save(Config(settings={"echo": {"actions": {"run": {"prefix": "bound:"}}}}))
    response = invoke("echo", "run", "--text", "hello")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["result"] == {"text": "bound:hello"}
    assert asyncio.run(execute(runtime, "echo", inputs={"text": "python"})) == {
        "text": "bound:python"
    }
    assert all(job.input["action"] == "run" for job in runtime.jobstore.list())
    index = invoke("echo", "discover", "--action", "run")
    assert index.exit_code == 0, index.output


def test_named_default_can_scope_resources():
    class Example(Tool):
        name = "example"
        summary = "A single-operation tool"
        default_command = "infer"
        resources = {
            "guide": Resource(summary="Infer guidance", actions=("infer",), content="Describe it.")
        }

    index = discover_resources(Example(), action="infer")
    assert index["resources"][0]["id"] == "guide"


@pytest.mark.parametrize("command_name", ["", "BadName", "discover", "check", "probe"])
def test_invalid_or_reserved_default_commands_are_rejected(command_name):
    class Example(Tool):
        name = "example"
        summary = "Invalid default command"
        default_command = command_name

        async def execute(self, ctx, inputs, settings):
            return Empty()

    with pytest.raises(ToolkitError):
        discovery.validate(Example(), "example")


@pytest.mark.parametrize("command_name", ["discover", "check", "probe"])
def test_framework_commands_cannot_be_shadowed(command_name):
    async def execute(ctx, inputs, settings):
        return Empty()

    class Example(Tool):
        name = "example"
        summary = "Invalid named command"
        actions = {command_name: Action(Empty, Empty, execute)}

    with pytest.raises(ToolkitError, match="reserved"):
        discovery.validate(Example(), "example")


def test_root_help_distinguishes_tools_and_framework_commands(invoke):
    response = invoke("--help")
    assert response.exit_code == 0, response.output
    tools, commands = response.output.split("Tools:\n", 1)[1].split("Commands:\n", 1)
    assert "vlm" in tools
    assert all(name not in tools for name in ("configure ", "jobs ", "setup "))
    assert all(name in commands for name in ("configure", "jobs", "setup"))


def test_retained_actionless_plugin_job_still_runs(disk, runtime, monkeypatch):
    tool = discovery.resolve(runtime, "echo")
    job, _ = runtime.jobstore.create(
        "echo",
        {
            "tool": "echo",
            "action": "",
            "inputs": {"text": "legacy"},
            "settings": {"prefix": "saved:"},
            "definition": action_signature(tool.commands()["run"]),
        },
    )
    monkeypatch.setattr(runner, "Runtime", lambda: runtime)
    monkeypatch.setattr(sys, "argv", ["cosmos_toolkit.runner", job.job_id])
    runner.main()
    completed = runtime.jobstore.get(job.job_id)
    assert completed.status == "completed"
    assert completed.result == {"text": "saved:legacy"}
    assert completed.input["action"] == ""
