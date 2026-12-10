# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Schema descriptions and a transport-independent dispatcher used by every tool."""

from __future__ import annotations

import asyncio
import contextlib
import math
import sys
from typing import Any, get_args

from pydantic import BaseModel, SecretBytes, SecretStr, ValidationError

from .contracts import Context, Empty, Tool, ToolkitError
from .discovery import resolve
from .runtime import Runtime


class ActionDescription(Empty):
    summary: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class ToolDescription(Empty):
    name: str
    summary: str
    api_version: int
    settings_schema: dict[str, Any]
    actions: dict[str, ActionDescription]


def secret_type(annotation: Any, seen: frozenset[type] = frozenset()) -> bool:
    if annotation in (SecretStr, SecretBytes):
        return True
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation not in seen and any(
            secret_type(f.annotation, seen | {annotation}) for f in annotation.model_fields.values()
        )
    return any(secret_type(arg, seen) for arg in get_args(annotation))


def public(value: Any) -> Any:
    """Redact typed secrets recursively rather than relying on a plugin's JSON encoder."""
    if isinstance(value, SecretStr | SecretBytes):
        return "[REDACTED]"
    if isinstance(value, BaseModel):
        # JSON mode handles custom field serializers; typed secrets are already masked by Pydantic.
        dumped = value.model_dump(mode="json")
        if isinstance(dumped, dict):
            for name, field in type(value).model_fields.items():
                if secret_type(field.annotation) and name in dumped:
                    dumped[name] = public(getattr(value, name))
        return dumped
    if isinstance(value, dict):
        return {str(k): public(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [public(v) for v in value]
    return value


def describe(tool: Tool, action: str | None = None) -> dict[str, Any]:
    commands = tool.commands()
    if action is not None:
        if action not in commands:
            raise ToolkitError("not_found", f"No action {action!r} on tool {tool.name!r}", 5)
        commands = {action: commands[action]}
    return {
        "name": tool.name,
        "summary": tool.summary,
        "api_version": tool.api_version,
        "settings_schema": tool.Settings.model_json_schema(by_alias=False),
        "actions": {
            name: {
                "summary": command.summary,
                "input_schema": command.Input.model_json_schema(by_alias=False),
                "output_schema": command.Output.model_json_schema(by_alias=False),
            }
            for name, command in commands.items()
        },
    }


async def call_action(action, ctx: Context, inputs, settings) -> Any:
    with contextlib.redirect_stdout(sys.stderr):
        output = await action.run(ctx, inputs, settings)
    if not isinstance(output, action.Output):
        raise ToolkitError("output_contract", "Tool did not return its declared Output model")
    output = action.Output.model_validate(
        output.model_dump(mode="python"), by_name=True, by_alias=False
    )
    return public(output)


async def execute(
    runtime: Runtime,
    tool_name: str,
    action_name: str = "",
    inputs: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    *,
    asynchronous: bool = False,
    idempotency_key: str | None = None,
    timeout: float | None = None,
) -> Any:
    """The only execution pipeline: resolve, validate, bind settings, await, validate output."""
    from .execution import CURRENT_JOB, LAST_JOB, action_signature, launch, run_job

    LAST_JOB.set(None)
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ToolkitError("invalid_input", "Timeout must be finite and positive", 2)
    tool = resolve(runtime, tool_name)
    action = tool.commands().get(action_name)
    if action is None:
        raise ToolkitError("not_found", f"No action {action_name!r} on {tool_name!r}", 5)
    settings = settings or {}
    if set(settings) - tool.Settings.model_fields.keys():
        raise ToolkitError("invalid_input", "Unknown settings override", 2)
    if any(secret_type(tool.Settings.model_fields[name].annotation) for name in settings):
        raise ToolkitError("invalid_input", "Pass secrets through configuration or environment", 2)
    supplied = inputs or {}
    # Models may choose extra='ignore'; the command boundary always rejects unknown arguments.
    if set(supplied) - action.Input.model_fields.keys():
        raise ToolkitError("invalid_input", "Unknown input fields", 2)
    try:
        parsed = action.Input.model_validate(supplied, by_name=True, by_alias=False)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
        raise ToolkitError("invalid_input", f"Invalid input fields: {fields}", 2) from exc
    bound = runtime.settings(tool, settings)
    if timeout is None:
        timeout = getattr(bound, "timeout", None)
    if timeout is not None:
        try:
            valid_timeout = not isinstance(timeout, bool) and math.isfinite(timeout) and timeout > 0
        except TypeError:
            valid_timeout = False
        if not valid_timeout:
            raise ToolkitError(
                "configuration", "Tool timeout must be a positive number of seconds or null", 3
            )
    if not tool.record_jobs:
        if asynchronous or idempotency_key is not None:
            raise ToolkitError(
                "invalid_input", "Plugin management is synchronous and does not create jobs", 2
            )
        try:
            async with asyncio.timeout(timeout):
                return await call_action(action, Context(runtime), parsed, bound)
        except ToolkitError:
            raise
        except (Exception, SystemExit) as exc:
            raise ToolkitError(
                "execution", f"Tool execution failed ({type(exc).__name__})"
            ) from exc
    parent = CURRENT_JOB.get()
    job, created = runtime.jobstore.create(
        tool_name + ("." + action_name if action_name else ""),
        {
            "tool": tool_name,
            "action": action_name,
            "inputs": public(parsed),
            "settings": runtime.snapshot_settings(tool, bound),
            "definition": action_signature(action),
        },
        key=idempotency_key,
        parent_id=parent.job_id if parent else None,
        timeout=timeout,
    )
    if created:
        from .tracing import Trace

        Trace(runtime.home, job).event("job_submitted")
        job = launch(runtime, job) if asynchronous else await run_job(runtime, job, tool, action)
    record = runtime.jobstore.record(job.job_id)
    job = runtime.jobstore.get(job.job_id)
    LAST_JOB.set(record)
    if asynchronous and job.status in {"running", "completed"}:
        return record
    if job.status == "running":
        exc = ToolkitError("running", "Existing job is still running; use cosmos jobs wait", 4)
        exc.job = record
        raise exc
    if job.status != "completed":
        error = job.error or {"code": job.status, "message": "Job stopped", "exit_code": 1}
        exc = ToolkitError(error["code"], error["message"], error.get("exit_code", 1))
        exc.job = record
        raise exc
    return job.result
