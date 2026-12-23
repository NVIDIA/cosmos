# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Readiness has no durable-job side effects and never substitutes for a probe."""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Any

from pydantic import BaseModel

from . import __version__
from .contracts import Context, Tool, ToolkitError
from .runtime import Runtime


def _step(runtime: Runtime, tool: Tool, code: str) -> str:
    """The next action for a check that failed with this code."""
    if code != "configuration":
        return f"Inspect cosmos {tool.name} --help and its configured dependencies"
    env = f"COSMOS_{tool.name}".upper().replace("-", "_")
    fix = "Set them"
    if tool.name in ("generate", "vlm"):  # the tools cosmos configure binds
        fix = "Run cosmos configure --endpoint with the server's URL, or set them"
    return (
        f"{fix} under settings.{tool.name} in {runtime.config_path} or as {env}_<FIELD>; "
        f"flags and {env}_<FIELD> override the file; see cosmos {tool.name} --help"
    )


async def _functions(
    ctx: Context,
    tool: Tool,
    overrides: dict[str, Any],
    own: dict[str, Any],
    result: dict[str, Any],
) -> BaseModel | None:
    """Check each action's binding once, when the file gives actions settings of their own.

    An action with neither settings of its own nor an endpoint set for the whole tool is not
    configured and is left out. Any other whose settings do not resolve is a blocker.
    """
    runtime = ctx.runtime
    commands = tool.commands()
    variable = f"COSMOS_{tool.name}_ENDPOINT".upper().replace("-", "_")
    groups: list[tuple[BaseModel, list[str]]] = []
    for name in (name for name in commands if name):
        try:
            settings = runtime.settings(tool, overrides, name)
        except ToolkitError as exc:
            shared = runtime.configured(tool, name).get("endpoint") is not None
            if name in own or shared or variable in os.environ or "endpoint" in overrides:
                result["blockers"].append(
                    {
                        "code": exc.code,
                        "message": f"{name}: {exc}",
                        "next_action": _step(runtime, tool, exc.code),
                    }
                )
                result["capabilities"][name] = False
            continue
        members = next((m for bound, m in groups if bound == settings), None)
        if members is None:
            groups.append((settings, [name]))
        else:
            members.append(name)
    functions: dict[str, Any] = {}
    for settings, members in groups:
        with contextlib.redirect_stdout(sys.stderr):
            details = await tool.check(ctx, settings)
        blockers = details.pop("blockers", [])
        result["blockers"] += [b for b in blockers if b not in result["blockers"]]
        known = details.pop("capabilities", {})
        # Preserve explicit unknowns. Only an omitted capability defaults to enabled.
        result["capabilities"] |= {k: v for k, v in known.items() if k not in commands}
        result["capabilities"] |= {m: not blockers and known.get(m, True) for m in members}
        functions |= dict.fromkeys(members, details)
    result["functions"] = functions
    return groups[0][0] if groups else None


async def check(
    runtime: Runtime,
    tool: Tool,
    *,
    probe: bool = False,
    overrides: dict[str, Any] | None = None,
    action: str | None = None,
) -> dict[str, Any]:
    """Check one binding: the action's, or the tool's for every action.

    When the config file gives actions settings of their own, the tool's check covers each
    configured action instead and reports it under functions.
    """
    result: dict[str, Any] = {
        "tool": tool.name,
        "ready": False,
        "versions": {"toolkit": __version__},
        "capabilities": {},
        "blockers": [],
    }
    ctx = Context(runtime, probing=probe, probe_action=action if probe else None)
    try:
        own = runtime.action_settings(tool) if tool.settings_from_config else {}
        if action or not own:
            settings = runtime.settings(tool, overrides or {}, action or "")
            with contextlib.redirect_stdout(sys.stderr):
                details = await tool.check(ctx, settings)
            result.update(details)
            unable = action and result["capabilities"].get(action) is False
            if result["blockers"]:  # as for each function: a blocked binding runs no action
                commands = tool.commands()
                result["capabilities"] = {
                    k: False if k in commands else v for k, v in result["capabilities"].items()
                }
            if unable:
                result["blockers"].append(
                    {
                        "code": "configuration",
                        "message": f"The model or backend these settings name cannot run {action}",
                        "next_action": _step(runtime, tool, "configuration"),
                    }
                )
        else:
            settings = await _functions(ctx, tool, overrides or {}, own, result)
        if not action and not result["blockers"]:
            # Not ready when no action can run, as each action's own check would say.
            names = [name for name in tool.commands() if name]
            capable = result["capabilities"]
            # Only configured actions are listed when using per-action settings.
            # Unknown support is allowed, but an unconfigured action cannot run.
            runs = [
                name
                for name in names
                if (not own or name in capable) and capable.get(name) is not False
            ]
            if names and not runs:
                result["blockers"].append(
                    {
                        "code": "configuration",
                        "message": f"No {tool.name} action can run with the model or backend "
                        "its settings name",
                        "next_action": _step(runtime, tool, "configuration"),
                    }
                )
        if probe and not result["blockers"]:
            with contextlib.redirect_stdout(sys.stderr):
                result["probe"] = await tool.probe(ctx, settings)
        result["ready"] = not result["blockers"]
    except (Exception, SystemExit) as exc:
        code = exc.code if isinstance(exc, ToolkitError) else "readiness"
        result["blockers"].append(
            {
                "code": code,
                "message": str(exc)
                if isinstance(exc, ToolkitError)
                else f"Check failed ({type(exc).__name__})",
                "next_action": _step(runtime, tool, code),
            }
        )
    return result
