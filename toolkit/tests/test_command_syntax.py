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
    assert "--check" in help_result.output
    commands = ["guide", "probe"]
    if operation:
        commands.append(operation)
    for name in commands:
        assert name in help_result.output
        response = invoke(tool, name, "--help")
        assert response.exit_code == 0, response.output
        if name == "probe" or name == operation:
            assert "probe_unavailable" in response.output
    index = invoke(tool, "guide")
    assert index.exit_code == 0, index.output
    assert json.loads(index.stdout)["result"]["tool"] == tool


@pytest.mark.parametrize(
    "arguments",
    [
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


def test_vlm_schema_and_help_describe_direct_execution(invoke):
    response = invoke("plugin", "schema", "--tool", "vlm")
    assert response.exit_code == 0, response.output
    actions = json.loads(response.stdout)["result"]["actions"]
    assert set(actions) == {""}
    assert "prompt" in actions[""]["input_schema"]["properties"]
    assert "--prompt" in invoke("vlm", "--help").output
    response = invoke("vlm", "execute", "--help")
    assert response.exit_code == 0, response.output
    assert "--prompt" in response.output
    selected = invoke("plugin", "schema", "--tool", "vlm", "--action", "execute")
    assert selected.exit_code == 0, selected.output
    assert json.loads(selected.stdout)["result"]["actions"] == actions


@pytest.mark.parametrize(("default_command", "alias"), [("", "execute"), ("infer", "infer")])
def test_default_plugin_command_matches_schema_settings_and_python_calls(
    disk, runtime, invoke, monkeypatch, default_command, alias
):
    tool = discovery.resolve(runtime, "echo")
    monkeypatch.setattr(type(tool), "default_command", default_command)
    assert set(describe(tool)["actions"]) == {""}
    assert set(describe(tool, alias)["actions"]) == {""}
    runtime.save(Config(settings={"echo": {"prefix": "bound:"}}))
    args = ("--text", "hello", "--idempotency-key", "same-call")
    implicit = invoke("echo", *args)
    explicit = invoke("echo", alias, *args)
    assert implicit.exit_code == explicit.exit_code == 0, (implicit.output, explicit.output)
    result = json.loads(implicit.stdout)
    repeated = json.loads(explicit.stdout)
    assert repeated["job"]["job_id"] == result["job"]["job_id"]
    assert repeated["result"] == result["result"]
    assert result["result"] == {"text": "bound:hello"}
    assert len(runtime.jobstore.list()) == 1
    assert asyncio.run(execute(runtime, "echo", inputs={"text": "python"})) == {
        "text": "bound:python"
    }
    assert all(job.type == "echo" and job.input["action"] == "" for job in runtime.jobstore.list())
    index = invoke("echo", "guide")
    assert index.exit_code == 0, index.output


def test_named_default_can_scope_resources():
    async def infer(ctx, inputs, settings):
        return Empty()

    class Example(Tool):
        name = "example"
        summary = "A single-operation tool"
        default_command = "infer"
        actions = {"infer": Action(Empty, Empty, infer)}
        resources = {
            "guide": Resource(summary="Infer guidance", actions=("infer",), content="Describe it.")
        }

    index = discover_resources(Example(), action="infer")
    assert index["resources"][0]["id"] == "guide"


@pytest.mark.parametrize("command_name", ["BadName", "guide", "probe"])
def test_invalid_or_reserved_default_commands_are_rejected(command_name):
    class Example(Tool):
        name = "example"
        summary = "Invalid default command"
        default_command = command_name

        async def execute(self, ctx, inputs, settings):
            return Empty()

    with pytest.raises(ToolkitError):
        discovery.validate(Example(), "example")


@pytest.mark.parametrize("command_name", ["guide", "probe"])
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
            "definition": action_signature(tool.commands()[""]),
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
def test_direct_execution_keeps_framework_names_in_input_values(disk, runtime, invoke, arguments):
    response = invoke("echo", *arguments)
    assert response.exit_code == 0, response.output
    jobs = runtime.jobstore.list()
    assert len(jobs) == 1
    assert jobs[0].result == {"text": "--check" if "--check" in arguments else "guide"}
    assert jobs[0].type == "echo" and jobs[0].input["action"] == ""


def test_bare_tool_invokes_default_with_input_defaults(disk, runtime, invoke, monkeypatch):
    tool = discovery.resolve(runtime, "echo")

    async def run(self, ctx, inputs, settings):
        return Empty()

    monkeypatch.setattr(type(tool), "Input", Empty)
    monkeypatch.setattr(type(tool), "Output", Empty)
    monkeypatch.setattr(type(tool), "execute", run)
    response = invoke("echo")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["result"] == {}
    assert runtime.jobstore.list()[0].input["action"] == ""


def test_multi_action_tool_can_declare_default_execution(disk, runtime, invoke, monkeypatch):
    tool = discovery.resolve(runtime, "echo")

    async def run(ctx, inputs, settings):
        return tool.Output(text=inputs.text)

    monkeypatch.setattr(
        type(tool),
        "actions",
        {
            "cmd1": Action(tool.Input, tool.Output, run),
            "other": Action(tool.Input, tool.Output, run),
        },
    )
    monkeypatch.setattr(type(tool), "execute", Tool.execute)
    monkeypatch.setattr(type(tool), "default_command", "cmd1")
    args = ("--text", "default", "--idempotency-key", "same-call")
    response = invoke("echo", *args)
    explicit = invoke("echo", "cmd1", *args)
    assert response.exit_code == 0, response.output
    assert explicit.exit_code == 0, explicit.output
    result = json.loads(response.stdout)
    repeated = json.loads(explicit.stdout)
    assert repeated["job"]["job_id"] == result["job"]["job_id"]
    assert result["result"] == repeated["result"] == {"text": "default"}
    [job] = runtime.jobstore.list()
    assert job.type == "echo.cmd1" and job.input["action"] == "cmd1"
    assert asyncio.run(execute(runtime, "echo", inputs={"text": "python"})) == {"text": "python"}
    assert invoke("echo", "other", "--text", "named").exit_code == 0


def test_default_alias_does_not_shadow_existing_named_action(disk, runtime, invoke, monkeypatch):
    async def run(ctx, inputs, settings):
        return Empty()

    tool = discovery.resolve(runtime, "echo")
    monkeypatch.setattr(type(tool), "execute", Tool.execute)
    action = Action(Empty, Empty, run)
    monkeypatch.setattr(type(tool), "actions", {"": action, "execute": action})

    for args, kind in ((("echo",), "echo"), (("echo", "execute"), "echo.execute")):
        response = invoke(*args)
        assert response.exit_code == 0, response.output
        job_id = json.loads(response.stdout)["job"]["job_id"]
        assert runtime.jobstore.get(job_id).type == kind

    monkeypatch.setattr(type(tool), "default_command", "execute")
    response = invoke("echo")
    assert response.exit_code == 3, response.output
    assert json.loads(response.stdout)["error"]["code"] == "plugin_contract"
    assert "conflicts with a named action" in response.output


@pytest.mark.parametrize("default", ["probe", "guide", "missing"])
def test_multi_action_tool_rejects_a_default_outside_its_execution_actions(
    disk, runtime, invoke, monkeypatch, default
):
    probe_calls = []

    async def run(ctx, inputs, settings):
        pytest.fail("An invalid default must never run an action")

    async def probe(self, ctx, settings):
        probe_calls.append(True)
        return {}

    tool = discovery.resolve(runtime, "echo")
    monkeypatch.setattr(type(tool), "execute", Tool.execute)
    monkeypatch.setattr(
        type(tool), "actions", dict.fromkeys(("read", "write"), Action(Empty, Empty, run))
    )
    monkeypatch.setattr(type(tool), "default_command", default)
    monkeypatch.setattr(type(tool), "probe", probe)

    response = invoke("echo")
    assert response.exit_code == 3, response.output
    assert json.loads(response.stdout)["error"] == {
        "code": "plugin_contract",
        "message": f"Default command {default!r} must name a tool execution action",
    }
    assert probe_calls == []
    assert not (runtime.home / "jobs.sqlite3").exists()


@pytest.mark.parametrize("tool", ["generate", "plugin"])
def test_multi_action_tool_without_default_does_not_guess(tool, invoke, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Missing defaults must not resolve settings or create jobs")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    response = invoke(tool)
    tool_human = invoke(tool, "--human")
    root_human = invoke("--human", tool)
    assert response.exit_code == tool_human.exit_code == root_human.exit_code == 2
    error = json.loads(response.stdout)["error"]
    assert "has no default command" in error["message"]
    assert (
        tool_human.stdout == root_human.stdout == f"Error [{error['code']}]: {error['message']}\n"
    )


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
        ("echo", "--check", "--human"),
        ("--human", "echo", "--check"),
        ("plugin", "--check"),
    ],
)
def test_implicit_readiness_checks_do_not_create_jobs(disk, invoke, monkeypatch, arguments):
    def forbidden(*args, **kwargs):
        raise AssertionError("Readiness checks must not create jobs")

    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    response = invoke(*arguments)
    assert response.exit_code == 0, response.output


def test_human_readiness_failure_shows_blocker_and_next_action(invoke, runtime):
    machine = invoke("generate", "--check")
    human = invoke("--human", "generate", "--check")

    assert machine.exit_code == human.exit_code == 3
    report = json.loads(machine.stdout)
    assert report["ok"] is report["result"]["ready"] is False
    assert report["error"] == {
        "code": "configuration",
        "message": "Tool is not ready; see blockers",
    }
    [blocker] = report["result"]["blockers"]
    assert blocker["code"] == "configuration"
    assert "endpoint" in blocker["message"]
    assert "cosmos configure --endpoint" in blocker["next_action"]
    assert blocker["message"] in human.stdout
    assert blocker["next_action"] in human.stdout
    assert not (runtime.home / "jobs.sqlite3").exists()


@pytest.mark.parametrize("tool", ["generate", "vlm", "plugin", "echo"])
def test_framework_check_is_a_flag(disk, invoke, tool):
    response = invoke(tool, "check")
    assert response.exit_code == 2
    assert "No such command 'check'" in response.output


def test_plugin_can_define_a_check_action(disk, runtime, invoke, monkeypatch):
    async def run(ctx, inputs, settings):
        return Empty()

    tool = discovery.resolve(runtime, "echo")
    monkeypatch.setattr(type(tool), "execute", Tool.execute)
    monkeypatch.setattr(type(tool), "actions", {"check": Action(Empty, Empty, run)})
    readiness = invoke("echo", "--check")
    assert readiness.exit_code == 0, readiness.output
    assert json.loads(readiness.stdout)["result"]["ready"] is True
    response = invoke("echo", "check")
    assert response.exit_code == 0, response.output
    job_id = json.loads(response.stdout)["job"]["job_id"]
    assert runtime.jobstore.get(job_id).type == "echo.check"


def test_tool_probe_flag_and_subcommand_share_the_readiness_handler(invoke, monkeypatch):
    async def check(runtime, tool, *, probe=False):
        return {"ready": not probe, "tool": tool.name}

    monkeypatch.setattr("cosmos_toolkit.readiness.check", check)
    subcommand = invoke("plugin", "probe")
    response = invoke("plugin", "--probe")
    assert response.exit_code == subcommand.exit_code == 3
    assert json.loads(response.stdout) == json.loads(subcommand.stdout)


def test_plugin_probe_runs_its_optional_hook_without_creating_a_job(disk, invoke, runtime):
    with (disk / "__init__.py").open("a") as plugin:
        plugin.write("""
    async def check(self, ctx, settings):
        return {"capabilities": {"sample": True}, "blockers": []}
    async def probe(self, ctx, settings):
        return {"sample": settings.prefix}
""")

    check = invoke("echo", "--check")
    assert check.exit_code == 0, check.output
    assert "probe" not in json.loads(check.stdout)["result"]

    for args, expected in ((["probe"], ""), (["--probe", "--prefix", "override:"], "override:")):
        response = invoke("echo", *args)
        assert response.exit_code == 0, response.output
        result = json.loads(response.stdout)["result"]
        assert result["ready"] and result["blockers"] == []
        assert result["probe"] == {"sample": expected}
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_alias_readiness_probe_and_execution_use_the_same_endpoint(
    disk, runtime, invoke, monkeypatch
):
    monkeypatch.delenv("COSMOS_ECHO_ENDPOINT", raising=False)
    (disk / "__init__.py").write_text("""from cosmos_toolkit import Action, Empty, Tool
class Settings(Empty):
    endpoint: str
class Output(Empty):
    endpoint: str
async def run(ctx, inputs, settings):
    return Output(endpoint=settings.endpoint)
class Echo(Tool):
    name = "echo"
    summary = "Echo the selected endpoint"
    Settings = Settings
    actions = {"": Action(Empty, Output, run), "read": Action(Empty, Output, run)}
    async def check(self, ctx, settings):
        return {"endpoint": settings.endpoint}
    async def probe(self, ctx, settings):
        return {"endpoint": settings.endpoint}
""")
    shared = "https://shared.example"
    read = "https://read.example"
    runtime.save(
        Config(settings={"echo": {"endpoint": shared, "actions": {"read": {"endpoint": read}}}})
    )

    def result(*args):
        response = invoke("echo", *args)
        assert response.exit_code == 0, response.output
        return json.loads(response.stdout)["result"]

    assert result("--check")["functions"]["read"]["endpoint"] == read
    assert result("execute", "--check")["endpoint"] == shared
    probe = result("execute", "--probe")
    assert probe["endpoint"] == probe["probe"]["endpoint"] == shared
    assert not (runtime.home / "jobs.sqlite3").exists()
    assert result("execute")["endpoint"] == shared
    assert result("read")["endpoint"] == read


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
