# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Metadata-only discovery, lazy imports, ownership, and contract validation."""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata as metadata
import importlib.util
import inspect
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from . import __version__
from .builtins import builtin_tools
from .contracts import API_VERSION, Tool, ToolkitError
from .runtime import Runtime

MANIFEST = "cosmos-plugin.toml"
Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*$")]
REFERENCE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    summary: str
    distribution: Name
    requires_toolkit: str = ">=0.1,<0.2"
    listed: bool = True
    tools: dict[Name, str] = Field(min_length=1)

    @field_validator("requires_toolkit")
    @classmethod
    def version_range(cls, value: str) -> str:
        try:
            for clause in SpecifierSet(value):
                clause.contains("0")
        except (ValueError, InvalidSpecifier) as exc:
            raise ValueError("Invalid toolkit version range") from exc
        return value

    @field_validator("tools")
    @classmethod
    def references(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not REFERENCE.fullmatch(ref) for ref in value.values()):
            raise ValueError("Tools must use module:attribute references")
        return value

    @property
    def is_compatible(self) -> bool:
        return SpecifierSet(self.requires_toolkit).contains(Version(__version__), prereleases=True)


def read_manifest(path: Path) -> Manifest:
    try:
        return Manifest.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ToolkitError("plugin_manifest", f"Invalid plugin manifest: {path}", 3) from exc


@dataclass
class Plugin:
    name: str
    distribution: str | None
    version: str | None = None
    summary: str = ""
    tools: dict[str, Any] = field(default_factory=dict)
    manifest: Manifest | None = None
    folder: Path | None = None
    import_root: Path | None = None
    error: str | None = None


@dataclass
class Snapshot:
    plugins: list[Plugin]

    def plugin(self, name: str) -> Plugin:
        found = [p for p in self.plugins if p.name == name]
        if not found:
            raise ToolkitError("not_found", f"No installed plugin named {name!r}", 5)
        if len(found) > 1:
            raise ToolkitError("conflict", f"Multiple plugins named {name!r}", 3)
        if found[0].error:
            raise ToolkitError("plugin_load", str(found[0].error), 3)
        return found[0]

    def owners(self, name: str) -> list[Plugin]:
        return [p for p in self.plugins if name in p.tools]


def discover() -> Snapshot:
    """Do not import plugin modules or resolve user configuration here."""
    found: list[Plugin] = []
    by_distribution: dict[str, Plugin] = {}
    for entry in metadata.entry_points(group="cosmos.plugins"):
        dist = entry.dist
        plugin = Plugin(entry.name, dist.name if dist else None, dist.version if dist else None)
        found.append(plugin)
        if dist:
            by_distribution[dist.name] = plugin
        try:
            spec = importlib.util.find_spec(entry.value) if entry.value.isidentifier() else None
            folders = list(spec.submodule_search_locations or []) if spec else []
            if not folders:
                raise ToolkitError(
                    "plugin_manifest", "Manifest entry must name a top-level package", 3
                )
            plugin.folder = Path(folders[0])
            plugin.manifest = read_manifest(plugin.folder / MANIFEST)
            if plugin.manifest.name != entry.name:
                raise ToolkitError("plugin_manifest", "Entry point and manifest names differ", 3)
            if dist and canonical(plugin.manifest.distribution) != canonical(dist.name):
                raise ToolkitError(
                    "plugin_manifest", "Manifest and installed distribution names differ", 3
                )
            plugin.summary = plugin.manifest.summary
            plugin.tools.update(plugin.manifest.tools)
        except (ToolkitError, ImportError, ValueError) as exc:
            plugin.error = f"{plugin.name}: {exc}"
    for entry in metadata.entry_points(group="cosmos.tools"):
        dist = entry.dist
        key = dist.name if dist else None
        plugin = by_distribution.get(key) if key else None
        if plugin is None:
            plugin = Plugin(
                canonical(key) if key else entry.name, key, dist.version if dist else None
            )
            found.append(plugin)
            if key:
                by_distribution[key] = plugin
        previous = plugin.tools.get(entry.name)
        if previous is not None:
            if previous != entry.value:
                plugin.error = f"Tool {entry.name!r} has conflicting registrations"
            continue
        plugin.tools[entry.name] = entry
    for raw in os.environ.get("COSMOS_PLUGIN_PATH", "").split(os.pathsep):
        if not raw:
            continue
        root = Path(raw).expanduser()
        try:
            directories = sorted(root.iterdir())
        except OSError:
            continue
        for directory in directories:
            path = directory / MANIFEST
            if not path.is_file():
                continue
            try:
                manifest = read_manifest(path)
                plugin = Plugin(
                    manifest.name,
                    None,
                    summary=manifest.summary,
                    tools=dict(manifest.tools),
                    manifest=manifest,
                    folder=directory,
                    import_root=directory / "src" if (directory / "src").is_dir() else root,
                )
            except ToolkitError as exc:
                plugin = Plugin(directory.name, None, folder=directory, error=str(exc))
            found.append(plugin)
    return Snapshot(found)


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def validate(tool: Any, name: str) -> Tool:
    if not isinstance(tool, Tool) or tool.api_version != API_VERSION:
        raise ToolkitError("plugin_contract", f"{name!r} must implement Tool API {API_VERSION}", 3)
    if tool.name != name or not isinstance(tool.summary, str):
        raise ToolkitError("plugin_contract", f"Tool name/summary does not match {name!r}", 3)
    if tool.actions and type(tool).execute is not Tool.execute:
        raise ToolkitError("plugin_contract", "Use actions or execute, not both", 3)
    if not tool.actions and type(tool).execute is Tool.execute:
        raise ToolkitError("plugin_contract", f"{name!r} has no execute method or actions", 3)
    if not isinstance(tool.Settings, type) or not issubclass(tool.Settings, BaseModel):
        raise ToolkitError("plugin_contract", f"{name!r} needs a Pydantic Settings model", 3)
    reserved = {
        "help",
        "check",
        "probe",
        "human",
        "json",
        "asynchronous",
        "idempotency_key",
        "timeout",
    }
    if (reserved - {"timeout"}) & tool.Settings.model_fields.keys():
        raise ToolkitError("plugin_contract", "Settings collide with CLI control fields", 3)
    for action_name, action in tool.commands().items():
        if action_name in {"guide", "check", "probe"}:
            raise ToolkitError(
                "plugin_contract", f"Action {action_name!r} is reserved by the framework", 3
            )
        if reserved & action.Input.model_fields.keys():
            raise ToolkitError("plugin_contract", "Input collides with CLI control fields", 3)
        if (action_name != "" or tool.actions) and (
            not isinstance(action_name, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", action_name)
        ):
            raise ToolkitError("plugin_contract", f"Invalid action name {action_name!r}", 3)
        for model in (action.Input, action.Output):
            if not isinstance(model, type) or not issubclass(model, BaseModel):
                raise ToolkitError(
                    "plugin_contract", f"{name!r} needs Pydantic input/output models", 3
                )
        if not inspect.iscoroutinefunction(action.run):
            raise ToolkitError("plugin_contract", f"{name!r} actions must be async", 3)
        if set(action.Input.model_fields) & set(tool.Settings.model_fields):
            raise ToolkitError("plugin_contract", f"{name!r} input/settings fields overlap", 3)
    return tool


def load_plugin_tool(plugin: Plugin, name: str) -> Tool:
    if plugin.error:
        raise ToolkitError("plugin_load", plugin.error, 3)
    if plugin.manifest and not plugin.manifest.is_compatible:
        raise ToolkitError(
            "incompatible", f"Plugin {plugin.name!r} requires {plugin.manifest.requires_toolkit}", 3
        )
    reference = plugin.tools[name]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if isinstance(reference, metadata.EntryPoint):
                obj = reference.load()
            else:
                if plugin.import_root and str(plugin.import_root) not in sys.path:
                    sys.path.append(str(plugin.import_root))
                module, attribute = reference.split(":", 1)
                obj = importlib.import_module(module)
                for part in attribute.split("."):
                    obj = getattr(obj, part)
            tool = obj() if isinstance(obj, type) else obj
            return validate(tool, name)
    except (Exception, SystemExit) as exc:
        if isinstance(exc, ToolkitError):
            raise
        raise ToolkitError(
            "plugin_load", f"Cannot load tool {name!r} ({type(exc).__name__})", 3
        ) from exc


def resolve(runtime: Runtime, name: str) -> Tool:
    builtins = builtin_tools()
    if name in builtins:
        return validate(builtins[name], name)
    snapshot = discover()
    owners = snapshot.owners(name)
    if len(owners) != 1:
        code = "conflict" if owners else "not_found"
        raise ToolkitError(
            code, f"Tool {name!r} has {len(owners)} registrations", 3 if owners else 5
        )
    plugin = owners[0]
    snapshot.plugin(plugin.name)  # duplicate plugin names cannot bypass ownership checks
    state = runtime.config().plugins.get(plugin.name)
    if state and state.disabled:
        raise ToolkitError("disabled", f"Plugin {plugin.name!r} is disabled", 3)
    return load_plugin_tool(plugin, name)
