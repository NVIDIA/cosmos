# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Optional default execution and explicit framework commands share one parser."""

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
    [("vlm", "execute"), ("generate", "predict"), ("plugin", "list"), ("echo", "execute")],
)
def test_every_registered_tool_has_standard_command_help(disk, invoke, tool, operation):
    help_result = invoke(tool, "--help")
    assert help_result.exit_code == 0, help_result.output
    assert "COMMAND" in help_result.output
    for name in ("guide", "check", "probe", operation):
        assert name in help_result.output
        response = invoke(tool, name, "--help")
        assert response.exit_code == 0, response.output
    index = invoke(tool, "guide")
    assert index.exit_code == 0, index.output
    assert json.loads(index.stdout)["result"]["tool"] == tool


@pytest.mark.parametrize(
    "arguments",
    [
        ("generate", "--check"),
        ("plugin", "--check"),
        ("vlm", "--probe", "guide"),
        ("generate", "--probe", "guide"),
    ],
)
def test_invalid_default_calls_are_rejected_before_settings_or_execution(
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


def test_vlm_schema_and_help_agree_on_execute(invoke):
    response = invoke("plugin", "schema", "--tool", "vlm", "--action", "execute")
    assert response.exit_code == 0, response.output
    actions = json.loads(response.stdout)["result"]["actions"]
    assert set(actions) == {"execute"}
    assert "prompt" in actions["execute"]["input_schema"]["properties"]
    assert "--prompt" not in invoke("vlm", "--help").output
    assert "defaults to 'execute'" in invoke("vlm", "--help").output
    assert "--prompt" in invoke("vlm", "execute", "--help").output


def test_default_plugin_command_matches_schema_settings_and_python_calls(disk, runtime, invoke):
    tool = discovery.resolve(runtime, "echo")
    assert set(describe(tool)["actions"]) == {"execute"}
    assert set(describe(tool, "")["actions"]) == {"execute"}
    runtime.save(Config(settings={"echo": {"actions": {"execute": {"prefix": "bound:"}}}}))
    response = invoke("echo", "execute", "--text", "hello")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["result"] == {"text": "bound:hello"}
    assert asyncio.run(execute(runtime, "echo", inputs={"text": "python"})) == {
        "text": "bound:python"
    }
    assert all(job.input["action"] == "execute" for job in runtime.jobstore.list())
    index = invoke("echo", "guide", "--action", "execute")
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


@pytest.mark.parametrize("command_name", ["", "BadName", "guide", "check", "probe"])
def test_invalid_or_reserved_default_commands_are_rejected(command_name):
    class Example(Tool):
        name = "example"
        summary = "Invalid default command"
        default_command = command_name

        async def execute(self, ctx, inputs, settings):
            return Empty()

    with pytest.raises(ToolkitError):
        discovery.validate(Example(), "example")


@pytest.mark.parametrize("command_name", ["guide", "check", "probe"])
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
            "definition": action_signature(tool.commands()["execute"]),
        },
    )
    monkeypatch.setattr(runner, "Runtime", lambda: runtime)
    monkeypatch.setattr(sys, "argv", ["cosmos_toolkit.runner", job.job_id])
    runner.main()
    completed = runtime.jobstore.get(job.job_id)
    assert completed.status == "completed"
    assert completed.result == {"text": "saved:legacy"}
    assert completed.input["action"] == ""


@pytest.mark.parametrize(
    "arguments",
    [
        ("--text", "guide"),
        ("--text", "--check"),
        ("--json", '{"text":"guide"}'),
        ("--human", "--text", "guide"),
    ],
)
def test_omitted_command_matches_explicit_execution(disk, runtime, invoke, arguments):
    implicit = invoke("echo", *arguments)
    explicit = invoke("echo", "execute", *arguments)
    assert implicit.exit_code == explicit.exit_code == 0
    jobs = runtime.jobstore.list()
    assert len(jobs) == 2
    assert jobs[0].result == jobs[1].result
    assert all(job.input["action"] == "execute" for job in jobs)


def test_implicit_and_explicit_commands_share_idempotency(disk, invoke):
    implicit = invoke("echo", "--text", "hello", "--idempotency-key", "same")
    explicit = invoke("echo", "execute", "--text", "hello", "--idempotency-key", "same")
    assert implicit.exit_code == explicit.exit_code == 0
    assert (
        json.loads(implicit.stdout)["job"]["job_id"] == json.loads(explicit.stdout)["job"]["job_id"]
    )


def test_bare_tool_invokes_default_with_input_defaults(disk, runtime, invoke, monkeypatch):
    tool = discovery.resolve(runtime, "echo")

    async def run(ctx, inputs, settings):
        return Empty()

    monkeypatch.setattr(type(tool), "actions", {"execute": Action(Empty, Empty, run)})
    monkeypatch.setattr(type(tool), "execute", Tool.execute)
    response = invoke("echo")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["result"] == {}
    assert runtime.jobstore.list()[0].input["action"] == "execute"


def test_multi_action_tool_can_declare_default_execution(disk, runtime, invoke, monkeypatch):
    tool = discovery.resolve(runtime, "echo")

    async def run(ctx, inputs, settings):
        return tool.Output(text=inputs.text)

    monkeypatch.setattr(
        type(tool),
        "actions",
        {
            "execute": Action(tool.Input, tool.Output, run),
            "other": Action(tool.Input, tool.Output, run),
        },
    )
    monkeypatch.setattr(type(tool), "execute", Tool.execute)
    response = invoke("echo", "--text", "default")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["result"] == {"text": "default"}
    assert asyncio.run(execute(runtime, "echo", inputs={"text": "python"})) == {"text": "python"}
    assert invoke("echo", "other", "--text", "named").exit_code == 0


@pytest.mark.parametrize("tool", ["generate", "plugin"])
def test_multi_action_tool_without_default_does_not_guess(tool, invoke, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Missing defaults must not resolve settings or create jobs")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    response = invoke(tool)
    assert response.exit_code == 2
    assert "has no default 'execute' command" in json.loads(response.stdout)["error"]["message"]


def test_guide_does_not_resolve_settings_or_create_jobs(invoke, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Guidance must remain offline and independent of execution")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    assert invoke("vlm", "--human", "guide").exit_code == 0
    assert invoke("generate", "guide", "--action", "predict").exit_code == 0


@pytest.mark.parametrize(
    "arguments",
    [
        ("echo", "--check"),
        ("echo", "--human", "--check"),
        ("--human", "echo", "--check"),
    ],
)
def test_implicit_readiness_checks_do_not_create_jobs(disk, invoke, monkeypatch, arguments):
    def forbidden(*args, **kwargs):
        raise AssertionError("Readiness checks must not create jobs")

    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    response = invoke(*arguments)
    assert response.exit_code == 0, response.output


def test_default_input_help_does_not_execute(invoke, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Help must not resolve settings or create jobs")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    response = invoke("vlm", "--prompt", "not submitted", "--help")
    assert response.exit_code == 0
    assert "--prompt" in response.output


@pytest.mark.parametrize("tool", ["vlm", "generate", "plugin"])
def test_old_discover_command_is_not_an_alias(tool, invoke):
    response = invoke(tool, "discover")
    assert response.exit_code == 2
    assert "No such command 'discover'" in response.output
