# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Schema descriptions and a transport-independent dispatcher used by every tool."""

from __future__ import annotations

import contextlib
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


async def execute(
    runtime: Runtime,
    tool_name: str,
    action_name: str = "",
    inputs: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
) -> Any:
    """The only execution pipeline: resolve, validate, bind settings, await, validate output."""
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
    try:
        with contextlib.redirect_stdout(sys.stderr):
            output = await action.run(Context(runtime), parsed, bound)
        if not isinstance(output, action.Output):
            raise ToolkitError("output_contract", "Tool did not return its declared Output model")
        # Catch model_construct/unchecked mutations and invalid output before serialization.
        output = action.Output.model_validate(
            output.model_dump(mode="python"), by_name=True, by_alias=False
        )
        return public(output)
    except ToolkitError:
        raise
    except (Exception, SystemExit) as exc:
        # Exceptions may contain credentials; a plugin controls its own diagnostic stderr.
        raise ToolkitError("execution", f"Tool execution failed ({type(exc).__name__})") from exc
