# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Readiness has no durable-job side effects and never substitutes for a probe."""

from __future__ import annotations

import contextlib
import sys
from typing import Any

from . import __version__
from .contracts import Context, Tool, ToolkitError
from .runtime import Runtime


async def check(
    runtime: Runtime,
    tool: Tool,
    *,
    probe: bool = False,
    overrides: dict[str, Any] | None = None,
    action: str | None = None,
) -> dict[str, Any]:
    """Check each configured binding once; a tool with named actions reports them as functions.

    An action whose settings do not resolve is not configured: it is left out, unless no
    action resolves or it is the action asked for.
    """
    result: dict[str, Any] = {
        "tool": tool.name,
        "ready": False,
        "versions": {"toolkit": __version__},
        "capabilities": {},
        "blockers": [],
    }
    try:
        named = [name for name in tool.commands() if name]
        groups: list[tuple[Any, list[str]]] = []
        failure = None
        for name in [action] if action else named or [""]:
            try:
                settings = runtime.settings(tool, overrides or {}, name)
            except ToolkitError as exc:
                if action or not named:
                    raise
                failure = failure or exc
                continue
            members = next((m for bound, m in groups if bound == settings), None)
            if members is None:
                groups.append((settings, [name]))
            else:
                members.append(name)
        if not groups:
            raise failure
        functions: dict[str, Any] = {}
        for settings, members in groups:
            with contextlib.redirect_stdout(sys.stderr):
                details = await tool.check(Context(runtime), settings)
            blockers = details.pop("blockers", [])
            result["blockers"] += [b for b in blockers if b not in result["blockers"]]
            result["capabilities"] |= details.pop("capabilities", {})
            if named:
                result["capabilities"] |= dict.fromkeys(members, not blockers)
                functions |= dict.fromkeys(members, details)
            else:
                result.update(details)
        if named:
            result["functions"] = functions
        if probe and not result["blockers"]:
            with contextlib.redirect_stdout(sys.stderr):
                result["probe"] = await tool.probe(Context(runtime), groups[0][0])
        result["ready"] = not result["blockers"]
    except (Exception, SystemExit) as exc:
        code = exc.code if isinstance(exc, ToolkitError) else "readiness"
        step = f"Inspect cosmos {tool.name} --help and its configured dependencies"
        if code == "configuration":
            env = f"COSMOS_{tool.name}".upper().replace("-", "_")
            fix = "Set them"
            if tool.name in ("generate", "vlm"):  # the tools cosmos configure binds
                fix = "Run cosmos configure --base-url with the server's URL, or set them"
            step = (
                f"{fix} under settings.{tool.name} in {runtime.config_path} or as {env}_<FIELD>; "
                f"flags and {env}_<FIELD> override the file; see cosmos {tool.name} --help"
            )
        result["blockers"].append(
            {
                "code": code,
                "message": str(exc)
                if isinstance(exc, ToolkitError)
                else f"Check failed ({type(exc).__name__})",
                "next_action": step,
            }
        )
    return result
