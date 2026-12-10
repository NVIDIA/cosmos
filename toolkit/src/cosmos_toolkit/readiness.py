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
    runtime: Runtime, tool: Tool, *, probe: bool = False, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "tool": tool.name,
        "ready": False,
        "versions": {"toolkit": __version__},
        "capabilities": {},
        "blockers": [],
    }
    try:
        settings = runtime.settings(tool, overrides or {})
        with contextlib.redirect_stdout(sys.stderr):
            details = await tool.check(Context(runtime), settings)
        result.update(details)
        if probe and not result["blockers"]:
            with contextlib.redirect_stdout(sys.stderr):
                result["probe"] = await tool.probe(Context(runtime), settings)
        result["ready"] = not result["blockers"]
    except (Exception, SystemExit) as exc:
        code = exc.code if isinstance(exc, ToolkitError) else "readiness"
        action = f"Inspect cosmos {tool.name} --help and its configured dependencies"
        if code == "configuration":
            env = f"COSMOS_{tool.name}".upper().replace("-", "_")
            action = (
                f"Set them under settings.{tool.name} in {runtime.config_path} or as "
                f"{env}_<FIELD>; flags and {env}_<FIELD> override the file; "
                f"see cosmos {tool.name} --help"
            )
        result["blockers"].append(
            {
                "code": code,
                "message": str(exc)
                if isinstance(exc, ToolkitError)
                else f"Check failed ({type(exc).__name__})",
                "next_action": action,
            }
        )
    return result
