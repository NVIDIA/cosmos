# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Plugin management is a Tool, using the same schemas and dispatcher as any other plugin."""

from __future__ import annotations

from typing import Any

from . import catalog, discovery, installer
from .builtins import builtin_tools
from .contracts import Action, Context, Empty, Tool, ToolkitError
from .dispatch import ToolDescription
from .runtime import PluginState


class PluginListing(Empty):
    name: str
    summary: str = ""
    version: str | None = None
    distribution: str | None = None
    tools: list[str] = []
    enabled: bool
    error: str | None = None
    compatible: bool | None = None


class PluginList(Empty):
    plugins: list[PluginListing]


class SearchEntry(catalog.CatalogEntry):
    installed: bool
    compatible: bool


class SearchResult(Empty):
    plugins: list[SearchEntry]
    catalog: str
    cached_at: str | None = None


class PluginInfo(catalog.CatalogEntry):
    compatible: bool
    repository: str
    revision: str
    catalog: str
    cached_at: str | None = None


class StateResult(Empty):
    name: str
    enabled: bool


class InstallResult(StateResult):
    commit: str | None = None


class RemoveResult(Empty):
    name: str
    removed: bool


class Named(Empty):
    name: discovery.Name


class Search(Empty):
    query: str = ""


class Schema(Empty):
    tool: discovery.Name
    action: str | None = None


class Install(Named):
    enable: bool = True


def _plugin_item(plugin: discovery.Plugin, disabled: bool) -> dict[str, Any]:
    return {
        "name": plugin.name,
        "summary": plugin.summary,
        "version": plugin.version,
        "distribution": plugin.distribution,
        "tools": sorted(plugin.tools),
        "enabled": not disabled,
        "error": plugin.error,
        "compatible": plugin.manifest.is_compatible if plugin.manifest else None,
    }


async def list_plugins(ctx: Context, inputs: Empty, settings: Empty) -> PluginList:
    config = ctx.runtime.config()
    snapshot = discovery.discover()
    items = [
        _plugin_item(p, config.plugins.get(p.name, PluginState()).disabled)
        for p in snapshot.plugins
    ]
    names = {p.name for p in snapshot.plugins}
    items += [
        {"name": name, "enabled": False, "error": "Plugin is not installed"}
        for name in config.plugins
        if name not in names
    ]
    return PluginList(plugins=sorted(items, key=lambda p: p["name"]))


async def search(ctx: Context, inputs: Search, settings: Empty) -> SearchResult:
    view = catalog.read(ctx.runtime)
    installed = {p.name for p in discovery.discover().plugins}
    query = inputs.query.casefold()
    return SearchResult(
        **{
            "plugins": [
                {
                    **entry.model_dump(),
                    "installed": entry.name in installed,
                    "compatible": entry.is_compatible,
                }
                for entry in view.catalog.plugins
                if query in f"{entry.name} {entry.summary}".casefold()
            ],
            "catalog": view.source,
            "cached_at": view.cached_at,
        }
    )


async def info(ctx: Context, inputs: Named, settings: Empty) -> PluginInfo:
    view = catalog.read(ctx.runtime)
    entry = view.find(inputs.name)
    return PluginInfo(
        **{
            **entry.model_dump(),
            "compatible": entry.is_compatible,
            "repository": view.catalog.repository,
            "revision": view.catalog.revision,
            "catalog": view.source,
            "cached_at": view.cached_at,
        }
    )


async def schema(ctx: Context, inputs: Schema, settings: Empty) -> ToolDescription:
    from .dispatch import describe

    return ToolDescription.model_validate(
        describe(discovery.resolve(ctx.runtime, inputs.tool), inputs.action)
    )


def _check_enable(snapshot: discovery.Snapshot, name: str) -> discovery.Plugin:
    plugin = snapshot.plugin(name)
    builtins = builtin_tools()
    for tool_name in plugin.tools:
        if tool_name in builtins or len(snapshot.owners(tool_name)) != 1:
            raise ToolkitError(
                "conflict", f"Tool name {tool_name!r} is already registered or reserved", 3
            )
        discovery.load_plugin_tool(plugin, tool_name)
    return plugin


async def enable(ctx: Context, inputs: Named, settings: Empty) -> StateResult:
    with ctx.runtime.locked():
        plugin = _check_enable(discovery.discover(), inputs.name)
        config = ctx.runtime.config()
        state = config.plugins.setdefault(inputs.name, PluginState())
        state.disabled = False
        ctx.runtime.save(config)
    return StateResult(name=plugin.name, enabled=True)


async def disable(ctx: Context, inputs: Named, settings: Empty) -> StateResult:
    with ctx.runtime.locked():
        config = ctx.runtime.config()
        # Broken/absent plugins can still be disabled without importing them.
        if inputs.name not in config.plugins and not any(
            p.name == inputs.name for p in discovery.discover().plugins
        ):
            raise ToolkitError("not_found", f"No plugin named {inputs.name!r}", 5)
        config.plugins.setdefault(inputs.name, PluginState()).disabled = True
        ctx.runtime.save(config)
    return StateResult(name=inputs.name, enabled=False)


def _install(ctx: Context, inputs: Install) -> InstallResult:
    view = catalog.read(ctx.runtime)
    entry = view.find(inputs.name)
    builtins = builtin_tools()
    for tool_name in entry.tools:
        if tool_name in builtins:
            raise ToolkitError("conflict", f"The tool name {tool_name!r} is reserved", 3)
    config = ctx.runtime.config()
    previous = config.plugins.get(inputs.name)
    snapshot = discovery.discover()
    owners = [p for p in snapshot.plugins if p.name == inputs.name]
    if len(owners) > 1 or any(
        p.distribution is None
        or discovery.canonical(p.distribution) != discovery.canonical(entry.distribution)
        for p in owners
    ):
        raise ToolkitError("conflict", "Catalog plugin conflicts with a local plugin", 3)
    commit = installer.install(view, entry)
    # Persist provenance and a safe disabled state before loading installed code.
    config.plugins[inputs.name] = PluginState(
        disabled=True,
        source=view.source,
        commit=commit,
        distribution=entry.distribution,
    )
    ctx.runtime.save(config)
    off = not inputs.enable or (previous is not None and previous.disabled)
    if not off:
        _check_enable(discovery.discover(), inputs.name)
        config.plugins[inputs.name].disabled = False
        ctx.runtime.save(config)
    return InstallResult(name=inputs.name, enabled=not off, commit=commit)


async def install(ctx: Context, inputs: Install, settings: Empty) -> InstallResult:
    with ctx.runtime.locked():
        return _install(ctx, inputs)


async def update(ctx: Context, inputs: Named, settings: Empty) -> InstallResult:
    from .runtime import Runtime

    with ctx.runtime.locked():
        config = ctx.runtime.config()
        state = config.plugins.get(inputs.name)
        if not state or not state.source:
            raise ToolkitError("configuration", "Only catalog-installed plugins can be updated", 3)
        runtime = Runtime(ctx.runtime.home, ctx.runtime.catalog_override or state.source)
        return _install(Context(runtime), Install(name=inputs.name))


async def remove(ctx: Context, inputs: Named, settings: Empty) -> RemoveResult:
    with ctx.runtime.locked():
        config = ctx.runtime.config()
        snapshot = discovery.discover()
        found = [p for p in snapshot.plugins if p.name == inputs.name]
        if len(found) > 1:
            raise ToolkitError("conflict", "Multiple plugins have this name", 3)
        if not found and inputs.name not in config.plugins:
            raise ToolkitError("not_found", f"No plugin named {inputs.name!r}", 5)
        distribution = found[0].distribution if found else None
        if distribution and discovery.canonical(distribution) == "cosmos-toolkit":
            raise ToolkitError("configuration", "Cannot uninstall the running toolkit", 3)
        if distribution and any(
            p.name != inputs.name
            and p.distribution
            and discovery.canonical(p.distribution) == discovery.canonical(distribution)
            for p in snapshot.plugins
        ):
            raise ToolkitError(
                "shared_package", "Disable this plugin; its package also provides other plugins", 3
            )
        if distribution:
            # A failed uninstall leaves the plugin disabled with its provenance intact.
            config.plugins.setdefault(inputs.name, PluginState()).disabled = True
            ctx.runtime.save(config)
            installer.package_command("uninstall", distribution)
        elif found:
            raise ToolkitError(
                "local_plugin", "Remove the folder from COSMOS_PLUGIN_PATH or disable it", 3
            )
        config.plugins.pop(inputs.name, None)
        ctx.runtime.save(config)
    return RemoveResult(name=inputs.name, removed=True)


class PluginTool(Tool):
    name = "plugin"
    summary = "Discover, inspect, install and manage Cosmos plugins"
    settings_from_config = False
    actions = {
        "list": Action(
            Empty, PluginList, list_plugins, "List locally available plugins without imports"
        ),
        "search": Action(Search, SearchResult, search, "Search the repository plugin catalog"),
        "info": Action(Named, PluginInfo, info, "Inspect a catalog entry without installation"),
        "schema": Action(Schema, ToolDescription, schema, "Get JSON schemas for a tool or action"),
        "install": Action(
            Install, InstallResult, install, "Install a catalog plugin into the CLI environment"
        ),
        "update": Action(Named, InstallResult, update, "Refresh a catalog-installed plugin"),
        "remove": Action(Named, RemoveResult, remove, "Uninstall a plugin package"),
        "enable": Action(Named, StateResult, enable, "Validate and enable a plugin"),
        "disable": Action(Named, StateResult, disable, "Disable a plugin's commands"),
    }

    async def check(self, ctx: Context, settings: Empty) -> dict[str, Any]:
        """Ready when the selected catalog loads; report its source and plugin names."""
        try:
            view = catalog.read(ctx.runtime)
        except ToolkitError as exc:
            blocker = {
                "code": exc.code,
                "message": str(exc),
                "next_action": "Check the catalog source and the network, or select a catalog "
                "with --catalog, COSMOS_CATALOG or catalog in config.yaml",
            }
            result: dict[str, Any] = {"capabilities": {}, "blockers": [blocker]}
            # Not for a refused source, which can carry credentials, or an unreadable config.yaml.
            if exc.code != "configuration":
                result["catalog"] = catalog.selected(ctx.runtime)
            return result
        return {
            "capabilities": {},
            "blockers": [],
            "catalog": view.source,
            "cached_at": view.cached_at,
            "plugins": [entry.name for entry in view.catalog.plugins],
        }


PLUGIN_TOOL = PluginTool()
