# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Thin Click adapter: built-ins and external plugins go through identical command generation."""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from pathlib import Path
from textwrap import indent
from types import UnionType
from typing import Any, Union, get_args, get_origin

import click
from pydantic import BaseModel

from . import __version__
from .builtins import builtin_tools
from .configure import configure_command, summary
from .contracts import Action, Tool, ToolkitError
from .discovery import discover, external_guidance, resolve
from .dispatch import execute, secret_type
from .job_commands import commands as job_commands
from .onboarding import setup_command
from .runtime import Runtime
from .tool_discovery import discover_resources

_HUMAN: ContextVar[bool] = ContextVar("cosmos_human_output", default=False)


def _human_text(value: Any) -> str:
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            label = str(key).replace("_", " ")
            rendered = _human_text(item)
            if (isinstance(item, dict | list) and item) or "\n" in rendered:
                lines.append(f"{label}:\n{indent(rendered, '  ')}")
            else:
                lines.append(f"{label}: {rendered}")
        return "\n".join(lines) or "(none)"
    if isinstance(value, list):
        return (
            "\n".join("- " + _human_text(item).replace("\n", "\n  ") for item in value) or "(none)"
        )
    if value is None:
        return "(none)"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _human_option(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    if value:
        _HUMAN.set(True)


def human_option() -> click.Option:
    return click.Option(
        ["--human"],
        is_flag=True,
        is_eager=True,
        expose_value=False,
        callback=_human_option,
        help="Render output as readable text instead of JSON",
    )


def emit(value: Any) -> None:
    if not _HUMAN.get():
        click.echo(json.dumps(value, ensure_ascii=True))
    elif value["ok"] or "error" not in value:
        click.echo(_human_text(value["result"]))
    else:
        error = value["error"]
        click.echo(f"Error [{error['code']}]: {error['message']}")
        if blockers := value.get("result", {}).get("blockers"):
            click.echo(_human_text({"blockers": blockers}))


def _mapping(raw: str | None, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ToolkitError("invalid_input", f"{label} must be a JSON object", 2) from exc
    if not isinstance(value, dict):
        raise ToolkitError("invalid_input", f"{label} must be a JSON object", 2)
    return value


def _value(raw: str, annotation: Any) -> Any:
    members = (
        get_args(annotation) if get_origin(annotation) in (Union, UnionType) else (annotation,)
    )
    if any(member in (str, Path) for member in members):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _options(model: type[BaseModel], *, settings: bool = False) -> list[click.Option]:
    options = []
    for name, field in model.model_fields.items():
        if settings and name == "timeout":
            continue
        if secret_type(field.annotation):
            if settings:
                continue
            raise ToolkitError("plugin_contract", "Secret input fields are not CLI arguments", 3)
        if name in {
            "json",
            "help",
            "human",
            "check",
            "probe",
            "asynchronous",
            "idempotency_key",
            "timeout",
        }:
            raise ToolkitError("plugin_contract", f"Input field {name!r} is reserved by the CLI", 3)
        flag = name.replace("_", "-")
        boolean = field.annotation is bool
        declaration = f"--{flag}/--no-{flag}" if boolean else f"--{flag}"
        options.append(
            click.Option(
                [declaration, name],
                default=None,
                type=bool if boolean else str,
                help=field.description or ("Setting override" if settings else "Input"),
            )
        )
    return options


def guide_command(runtime: Runtime, tool: Tool | str) -> click.Command:
    def callback(
        action: str | None, resource_id: str | None, output_dir: Path | None, deployment: bool
    ) -> None:
        emit(
            {
                "ok": True,
                "result": discover_resources(
                    external_guidance(tool) if isinstance(tool, str) else tool,
                    action=action,
                    resource_id=resource_id,
                    output_dir=output_dir,
                    runtime=runtime,
                    deployment=deployment,
                ),
            }
        )

    return click.Command(
        "guide",
        help="Progressively explore guidance, prompt templates and sample assets; no inference.",
        callback=callback,
        params=[
            human_option(),
            click.Option(["--action"], help="Filter resources for a named tool action"),
            click.Option(["--id", "resource_id"], help="Read one resource from the index"),
            click.Option(
                ["--deployment"],
                is_flag=True,
                help="Match profiles to saved action deployments, offline and without credentials",
            ),
            click.Option(
                ["--output-dir"],
                type=click.Path(path_type=Path),
                help="Export the selected resource and related files into a new directory",
            ),
        ],
    )


def command(
    runtime: Runtime, tool: Tool, name: str, action: Action, *, alias: str | None = None
) -> click.Command:
    async def run(values: dict[str, Any]) -> Any:
        from .execution import LAST_JOB
        from .readiness import check

        checking = values.pop("check", False)
        probing = values.pop("probe", False)
        asynchronous = values.pop("asynchronous", False)
        idempotency_key = values.pop("idempotency_key", None)
        timeout = values.pop("timeout", None)
        raw_inputs = values.pop("json", None)
        inputs = _mapping(raw_inputs, "--json")
        overrides: dict[str, Any] = {}
        if timeout is not None and "timeout" in tool.Settings.model_fields:
            values["timeout"] = timeout
        flags = {key: value for key, value in values.items() if value is not None}
        if raw_inputs is not None and flags.keys() & action.Input.model_fields.keys():
            raise ToolkitError("invalid_input", "Use --json or input flags, not both", 2)
        for key, raw in flags.items():
            model = action.Input if key in action.Input.model_fields else tool.Settings
            destination = inputs if model is action.Input else overrides
            destination[key] = (
                _value(raw, model.model_fields[key].annotation) if isinstance(raw, str) else raw
            )
        if checking or probing:
            # Per-call setting flags count, so a check matches the call it precedes.
            result = await check(runtime, tool, probe=probing, overrides=overrides, action=name)
            return readiness_response(result)
        result = await execute(
            runtime,
            tool.name,
            name,
            inputs,
            overrides,
            asynchronous=asynchronous,
            idempotency_key=idempotency_key,
            timeout=timeout,
        )
        return {"ok": True, "result": result, "job": LAST_JOB.get()}

    def callback(**values: Any) -> None:
        emit(asyncio.run(run(values)))

    return click.Command(
        alias or name or tool.name,
        hidden=not (alias or name),
        callback=callback,
        help=action.summary or tool.summary,
        epilog=f"Guidance and examples: cosmos {tool.name} guide"
        + (f" --action {name}" if name else "")
        + (f"\n\n{tool.help_epilog.strip()}" if tool.help_epilog else ""),
        params=[
            human_option(),
            click.Option(["--check"], is_flag=True, help="Validate readiness; no inference or job"),
            click.Option(["--probe"], is_flag=True, help=READINESS_HELP["probe"]),
            click.Option(
                ["--async", "asynchronous"],
                is_flag=True,
                help="Run detached; return job immediately",
            ),
            click.Option(
                ["--idempotency-key"], help="Reattach to the same input without resubmitting"
            ),
            click.Option(
                ["--timeout"],
                type=click.FloatRange(min=0, min_open=True),
                help="Execution deadline in seconds",
            ),
            click.Option(["--json"], help="Input object as JSON; replaces input flags"),
            *_options(action.Input),
            *_options(tool.Settings, settings=True),
        ],
    )


def readiness_response(result: dict[str, Any]) -> dict[str, Any]:
    response = {"ok": result["ready"], "result": result}
    if not result["ready"]:
        response["error"] = {"code": "configuration", "message": "Tool is not ready; see blockers"}
        emit(response)
        raise click.exceptions.Exit(3)
    return response


def run_readiness(runtime: Runtime, tool: Tool, *, probe: bool) -> None:
    from .readiness import check

    emit(readiness_response(asyncio.run(check(runtime, tool, probe=probe))))


READINESS_HELP = {
    "check": "Check configured tool readiness; no inference or job.",
    "probe": "Check readiness, then run a minimal request if supported. "
    "Tools without a probe report probe_unavailable.",
}


def readiness_option(runtime: Runtime, tool: Tool, name: str) -> click.Option:
    def callback(ctx: click.Context, param: click.Parameter, value: bool) -> None:
        if value and not ctx.resilient_parsing:
            run_readiness(runtime, tool, probe=name == "probe")
            ctx.exit()

    return click.Option(
        [f"--{name}"],
        is_flag=True,
        expose_value=False,
        callback=callback,
        help=READINESS_HELP[name],
    )


def probe_command(runtime: Runtime, tool: Tool) -> click.Command:
    def callback() -> None:
        run_readiness(runtime, tool, probe=True)

    return click.Command(
        "probe",
        help=READINESS_HELP["probe"],
        params=[human_option()],
        callback=callback,
    )


def tools() -> list[dict[str, Any]]:
    """A metadata-only capability list remains available even with broken plugin imports/config."""
    snapshot = discover()
    builtins = builtin_tools()
    # Keep the management command first in both human and machine discovery.
    names = sorted(builtins, key=lambda name: (name != "plugin", name))
    result = [{"name": name, "summary": builtins[name].summary, "plugin": None} for name in names]
    for name in sorted({name for p in snapshot.plugins for name in p.tools} - builtins.keys()):
        owners = snapshot.owners(name)
        result.append(
            {
                "name": name,
                "summary": owners[0].summary,
                "plugin": owners[0].name,
                "conflict": len(owners) > 1,
                "error": owners[0].error,
            }
        )
    return result


class ToolCommands(click.Group):
    """Route omitted command names before parsing command-specific options."""

    def __init__(self, *args: Any, default_command: str | None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.default_command = default_command
        if default_command is not None:
            self.subcommand_metavar = "[COMMAND] [ARGS]..."

    def format_options(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        click.Command.format_options(self, ctx, formatter)
        if direct := self.commands.get(""):
            group_options = {param.name for param in self.get_params(ctx)}
            rows = [
                record
                for param in direct.get_params(ctx)
                if param.name not in group_options and (record := param.get_help_record(ctx))
            ]
            if rows:
                with formatter.section("Execution options"):
                    formatter.write_dl(rows)
        self.format_commands(ctx, formatter)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        args = list(args)
        index = 0
        while index < len(args) and args[index] == "--human":
            index += 1
        # A readiness flag with action options still belongs to the default action.
        if (
            index < len(args)
            and args[index] in ("--check", "--probe")
            and all(arg in ("--human", "--help") for arg in args[index + 1 :])
        ):
            return super().parse_args(ctx, args)
        if index == len(args) or (args[index].startswith("-") and args[index] != "--help"):
            if self.default_command is None:
                if index:
                    # Apply tool-level output options before reporting the routing error.
                    super().parse_args(ctx, args[:index])
                raise ToolkitError(
                    "invalid_input",
                    f"Tool {self.name!r} has no default command; choose a command with --help.",
                    2,
                )
            args.insert(index, self.default_command)
        return super().parse_args(ctx, args)


class Commands(click.Group):
    def list_commands(self, ctx: click.Context) -> list[str]:
        return [item["name"] for item in tools()] + list(self.commands)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        runtime = ctx.ensure_object(Runtime)
        rows = []
        for item in tools():
            # What cosmos configure bound for the tool: its functions, model and server.
            bound = summary(runtime, item["name"])
            rows.append(
                (item["name"], item["summary"] + (f". Configured: {bound}" if bound else ""))
            )
        with formatter.section("Tools"):
            formatter.write_dl(rows)
        with formatter.section("Commands"):
            formatter.write_dl(
                [(name, cmd.get_short_help_str()) for name, cmd in self.commands.items()]
            )

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        name, *tool_args = args
        index = 0
        while index < len(tool_args) and tool_args[index] == "--human":
            index += 1
        # Route explicit guidance without loading the external tool's execution commands.
        if (
            tool_args[index : index + 1] == ["guide"]
            and name not in self.commands
            and name not in builtin_tools()
            and name in self.list_commands(ctx)
        ):
            runtime = ctx.ensure_object(Runtime)
            group = click.Group(
                name, params=[human_option()], commands={"guide": guide_command(runtime, name)}
            )
            return name, group, tool_args
        return super().resolve_command(ctx, args)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        runtime = ctx.ensure_object(Runtime)
        if cmd_name in self.commands:
            return self.commands[cmd_name]
        if cmd_name not in self.list_commands(ctx):
            return None
        tool = resolve(runtime, cmd_name)
        actions = tool.commands()
        requested_default = tool.action_name("")
        default_command = requested_default if requested_default in actions else None
        execution_commands = {
            name: command(runtime, tool, name, action) for name, action in actions.items()
        }
        alias = tool.default_alias()
        if alias:
            execution_commands[alias] = command(runtime, tool, "", actions[""], alias=alias)
        explicit_default = alias or default_command
        default_hint = (
            f"Command may be omitted (defaults to {explicit_default!r}). "
            f"Default options: cosmos {tool.name} {explicit_default} --help. "
            if explicit_default
            else ""
        )
        return ToolCommands(
            tool.name,
            help=tool.summary,
            epilog=default_hint
            + f"Guidance and examples: cosmos {tool.name} guide"
            + (f"\n\n{tool.help_epilog.strip()}" if tool.help_epilog else ""),
            default_command=default_command,
            params=[
                human_option(),
                *(readiness_option(runtime, tool, name) for name in READINESS_HELP),
            ],
            commands={
                **execution_commands,
                "guide": guide_command(runtime, tool),
                "probe": probe_command(runtime, tool),
            },
        )

    def main(self, *args: Any, standalone_mode: bool = True, **kwargs: Any) -> Any:
        token = _HUMAN.set(False)
        code = 0
        try:
            result = super().main(*args, standalone_mode=False, **kwargs)
            if isinstance(result, int):
                code = result
            else:
                return result
        except ToolkitError as exc:
            error = {"code": exc.code, "message": str(exc)}
            if exc.details is not None:
                error["details"] = exc.details
            if hasattr(exc, "job"):
                error.update({k: exc.job[k] for k in ("job_id", "trace_id")})
                for observation in reversed(exc.job.get("observations", [])):
                    if observation["record_type"] == "backend_request":
                        error["backend_request_id"] = observation["data"].get("backend_request_id")
                        break
            emit({"ok": False, "error": error, **({"job": exc.job} if hasattr(exc, "job") else {})})
            code = exc.exit_code
        except click.ClickException as exc:
            emit({"ok": False, "error": {"code": "invalid_input", "message": exc.format_message()}})
            code = 2
        except (KeyboardInterrupt, click.Abort):
            emit({"ok": False, "error": {"code": "cancelled", "message": "Command cancelled"}})
            code = 130
        except Exception as exc:
            emit(
                {
                    "ok": False,
                    "error": {"code": "internal", "message": f"Unexpected {type(exc).__name__}"},
                }
            )
            code = 1
        finally:
            _HUMAN.reset(token)
        if standalone_mode:
            raise SystemExit(code)
        return code


@click.group(cls=Commands, invoke_without_command=True)
@click.option("--describe", "describe_tools", is_flag=True, help="List command metadata as JSON")
@click.option("--catalog", help="Local catalog file or HTTPS URL (also COSMOS_CATALOG)")
@click.version_option(__version__)
@click.option(
    "--human",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=_human_option,
    help="Render output as readable text instead of JSON",
)
@click.pass_context
def cli(ctx: click.Context, describe_tools: bool, catalog: str | None) -> None:
    """Cosmos typed tools. Use 'plugin schema' for JSON schemas and --json for invocation."""
    if ctx.obj is None:
        ctx.obj = Runtime(catalog=catalog)
    elif catalog:
        ctx.obj.catalog_override = catalog
    if describe_tools:
        if ctx.invoked_subcommand:
            raise ToolkitError("invalid_input", "Use --describe without a tool command", 2)
        emit({"ok": True, "result": {"tools": tools()}})
    elif ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


cli.add_command(configure_command())
cli.add_command(job_commands())
cli.add_command(setup_command())


def main() -> None:
    cli()
