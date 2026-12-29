# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Schema descriptions and a transport-independent dispatcher used by every tool."""

from __future__ import annotations

import contextlib
import math
import sys
from typing import Any

from pydantic import BaseModel, SecretBytes, SecretStr, ValidationError

from .contracts import Empty, Tool, ToolkitError
from .discovery import resolve
from .runtime import Runtime, secret_type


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
    timeout = timeout if timeout is not None else tool.default_timeout
    if not math.isfinite(timeout) or timeout <= 0:
        raise ToolkitError("plugin_contract", "Tool default_timeout must be finite and positive", 3)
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
    # The settings and key reference the job runs with, from one read of config.yaml.
    with contextlib.redirect_stdout(sys.stderr):
        snapshot = tool.snapshot_settings(runtime, settings, action_name)
    parent = CURRENT_JOB.get()
    job, created = runtime.jobstore.create(
        tool_name + ("." + action_name if action_name else ""),
        {
            "tool": tool_name,
            "action": action_name,
            "inputs": public(parsed),
            "settings": snapshot,
            "definition": action_signature(action),
        },
        key=idempotency_key,
        parent_id=parent.job_id if parent else None,
        timeout=timeout,
    )
    if created:
        from .tracing import Trace

        Trace(runtime.home, job).event("job_submitted")
        if asynchronous:
            launch(runtime, job)
        else:
            await run_job(runtime, job, tool, action)
    # An idempotent retry can finish while we read it. Use one snapshot for the whole reply.
    record = runtime.jobstore.record(job.job_id)
    status = record["status"]
    LAST_JOB.set(record)
    if status == "running" or (asynchronous and status == "completed"):
        return record
    if status != "completed":
        error = record["error"] or {"code": status, "message": "Job stopped", "exit_code": 1}
        exc = ToolkitError(
            error["code"], error["message"], error.get("exit_code", 1), details=error.get("details")
        )
        exc.job = record
        raise exc
    return record["result"]
