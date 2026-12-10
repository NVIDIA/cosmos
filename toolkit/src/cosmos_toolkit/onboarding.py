# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Install the persistent CLI and register its packaged skill without copying a checkout."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

import click

from . import __version__
from .contracts import ToolkitError
from .runtime import Runtime, atomic_write

FRAMEWORK = "https://github.com/NVIDIA/cosmos-framework"
SERVING = FRAMEWORK + "/blob/main/.agents/skills/cookbooks/cosmos3/README.md"
HOSTS = {"codex": ".agents", "claude-code": ".claude"}


def register(runtime: Runtime, hosts: list[str], home: Path) -> list[dict[str, Any]]:
    source = Path(str(files("cosmos_toolkit").joinpath("assets/cosmos"))).resolve()
    if not (source / "SKILL.md").is_file():
        # Editable installs use the same source file that Hatch includes in the wheel.
        source = Path(__file__).resolve().parents[2] / "skills" / "cosmos"
    registrations = []
    changed: list[tuple[Path, str | None]] = []
    permission_changes: dict[Path, str | None] = {}
    manifest = runtime.home / "setup.json"
    with runtime.locked():
        try:
            owned = json.loads(manifest.read_text()) if manifest.exists() else {}
            if not isinstance(owned, dict):
                raise ValueError("Ownership record must be an object")
        except (OSError, ValueError) as exc:
            raise ToolkitError("configuration", "Cannot read setup ownership record", 3) from exc
        previous = dict(owned)
        try:
            for host in hosts:
                target = home / HOSTS[host] / "skills" / "cosmos"
                old = os.readlink(target) if target.is_symlink() else None
                if target.exists() or target.is_symlink():
                    if old != str(source) and owned.get(str(target)) != old:
                        raise ToolkitError(
                            "conflict", f"Existing skill is not owned by Cosmos: {target}", 3
                        )
                    if not target.is_symlink():
                        raise ToolkitError(
                            "conflict", f"Preserving existing skill directory: {target}", 3
                        )
                if old != str(source):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(".cosmos-setup-" + str(os.getpid()))
                    try:
                        temporary.symlink_to(source, target_is_directory=True)
                        os.replace(temporary, target)
                    finally:
                        temporary.unlink(missing_ok=True)
                    changed.append((target, old))
                from .permissions import configure

                permissions = configure(runtime, host, home, permission_changes)
                owned[str(target)] = str(source)
                registrations.append(
                    {
                        "host": host,
                        "skill": str(target),
                        "source": str(source),
                        "reload": "Start a new conversation to discover the skill",
                        "transport": "cli",
                        "permissions_written": permissions,
                    }
                )
            atomic_write(manifest, json.dumps(owned, indent=2) + "\n")
        except BaseException:
            for target, old in reversed(changed):
                target.unlink(missing_ok=True)
                if old is not None:
                    target.symlink_to(old, target_is_directory=True)
            for path, previous_text in permission_changes.items():
                if previous_text is None:
                    path.unlink(missing_ok=True)
                else:
                    atomic_write(path, previous_text)
            if previous:
                atomic_write(manifest, json.dumps(previous, indent=2) + "\n")
            raise
    return registrations


async def check_tools(runtime: Runtime, *, probe: bool = False) -> list[dict[str, Any]]:
    from .discovery import discover, resolve
    from .readiness import check

    results = []
    names = sorted({name for plugin in discover().plugins for name in plugin.tools})
    for name in names:
        try:
            tool = resolve(runtime, name)
            results.append(await check(runtime, tool, probe=probe))
        except ToolkitError as exc:
            results.append(
                {
                    "tool": name,
                    "ready": False,
                    "blockers": [
                        {
                            "code": exc.code,
                            "message": str(exc),
                            "next_action": f"Inspect cosmos plugin list and cosmos {name} --help",
                        }
                    ],
                }
            )
    return results


def setup_command() -> click.Command:
    @click.command("setup")
    @click.option(
        "--host", multiple=True, type=click.Choice(list(HOSTS)), help="Limit harness registration"
    )
    @click.option(
        "--source", help="Explicit trusted package path/URL/spec for persistent uv installation"
    )
    @click.option(
        "--probe",
        is_flag=True,
        help="Authorize a small end-to-end inference probe on each installed tool",
    )
    @click.option("--no-install", is_flag=True, help="Use an already persistent CLI environment")
    @click.option(
        "--local", "local_models", is_flag=True, help="Show Framework local-deployment handoff"
    )
    @click.pass_obj
    def setup(
        runtime: Runtime,
        host: tuple[str, ...],
        source: str | None,
        no_install: bool,
        probe: bool,
        local_models: bool,
    ) -> None:
        """Register Cosmos with installed harnesses, then hand off to agent onboarding."""
        from .cli import emit

        if not no_install:
            source = source or f"cosmos-toolkit=={__version__}"
            uv = shutil.which("uv")
            if not uv:
                raise ToolkitError("configuration", "Install uv, then rerun setup", 3)
            try:
                subprocess.run(
                    [uv, "tool", "install", source],
                    check=True,
                    stdout=sys.stderr,
                    stderr=sys.stderr,
                )
                result = subprocess.run(
                    [uv, "tool", "dir"], check=True, capture_output=True, text=True
                )
                executable = Path(result.stdout.strip()) / "cosmos-toolkit" / "bin" / "cosmos"
                args = [str(executable), "setup", "--no-install"]
                for name in host:
                    args.extend(["--host", name])
                if local_models:
                    args.append("--local")
                if probe:
                    args.append("--probe")
                result = subprocess.run(args, check=False)
                if result.returncode:
                    raise click.exceptions.Exit(result.returncode)
                return
            except (OSError, subprocess.CalledProcessError) as exc:
                raise ToolkitError(
                    "setup_install", "Persistent CLI installation failed; see stderr"
                ) from exc
        home = Path.home()
        hosts = list(host) or [
            name
            for name, folder in HOSTS.items()
            if shutil.which("codex" if name == "codex" else "claude")
            or (home / (".codex" if name == "codex" else folder)).is_dir()
        ]
        if not hosts:
            raise ToolkitError(
                "configuration",
                "No supported harness detected; select --host codex or claude-code",
                3,
            )
        registrations = register(runtime, list(dict.fromkeys(hosts)), home)
        readiness = asyncio.run(check_tools(runtime, probe=probe))
        cli_path = str(Path(sys.executable).with_name("cosmos"))
        result = {
            "version": __version__,
            "tools": readiness,
            "ready": bool(readiness) and all(tool["ready"] for tool in readiness),
            "executable": cli_path,
            "registrations": registrations,
            "framework_serving": SERVING,
            "local_deployment": "opt-in; follow Framework serving recipes"
            if local_models
            else "not requested",
            "next_action": "Start a new harness conversation and ask it to use Cosmos; "
            "discover installed tools, check and probe the selected tool, then run the first task",
            "path_action": "Ensure the executable directory is on the harness PATH",
        }
        blocked = bool(readiness) and not result["ready"]
        response = {"ok": not blocked, "result": result}
        if blocked:
            response["error"] = {
                "code": "configuration",
                "message": "Harness registered; tool readiness is blocked",
            }
        emit(response)
        if blocked:
            raise click.exceptions.Exit(3)

    return setup
