# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""cosmos configure: read what a server says about itself, then bind its functions in config.yaml.

Only metadata routes are read, never inference: /v1/models, /v1/metadata (a NIM's model_type),
the version (/version, or /v1/version on a NIM) and the routes in /openapi.json. Calls then use
the config with no discovery; flags and COSMOS_<TOOL>_<FIELD> override it.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import click
import httpx

from .builtins import builtin_tools
from .contracts import ToolkitError
from .endpoint_info import base_url, body, capabilities, listed, urls
from .http_client import async_client
from .onboarding import endpoint_url
from .runtime import Runtime

VIDEO = ("image2video", "predict", "transfer")
MEDIA = {"/images/generations", "/images/edits", "/videos", "/videos/sync"}
# The route under the /v1 base that each backend posts to.
ROUTES = {
    "openai": "/chat/completions",
    "vllm": "/chat/completions",
    "cosmos_reason_nim": "/chat/completions",
    "nim": "/infer",
    "openai.images.edits": "/images/edits",
    "openai.images.generations": "/images/generations",
    "trtllm.images.generations": "/images/generations",
    "openai.video.async": "/videos",
    "openai.video.sync": "/videos/sync",
}


def functions(name: str | None, model_type: str | None, routes: set[str]) -> dict[str, Any]:
    """The backend of each function a server serves: {"vlm": ..., "generate": {action: ...}}.

    A NIM's model_type names its kind. Other servers are read from their POST routes: a chat
    route counts only without media routes, since vLLM-Omni lists it beside them.
    """
    if name == "nim":
        if model_type == "reasoner":
            return {"vlm": "cosmos_reason_nim"}
        if model_type == "generator":
            return {"generate": dict.fromkeys(("text2image", *VIDEO), "nim")}
        return {}
    found: dict[str, Any] = {}
    if "/chat/completions" in routes and not routes & MEDIA:
        found["vlm"] = "vllm" if name == "vllm" else "openai"
    generate = {}
    if "/images/generations" in routes:
        prefix = "trtllm" if name == "trtllm" else "openai"
        generate["text2image"] = f"{prefix}.images.generations"
    # The sync route wins when a server serves both.
    for route, backend in (
        ("/videos", "openai.video.async"),
        ("/videos/sync", "openai.video.sync"),
    ):
        if route in routes:
            generate |= dict.fromkeys(VIDEO, backend)
    if "/images/edits" in routes:
        generate["image-edit"] = "openai.images.edits"
    if generate:
        found["generate"] = generate
    return found


async def discover(root: httpx.URL, base: httpx.URL, key: str | None) -> dict[str, Any]:
    """What the server says about itself, from its metadata routes."""
    top = str(root).rstrip("/")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with async_client(timeout=10, headers=headers) as client:

        async def get(url: str) -> Any:
            try:
                return body(await client.get(url))
            except httpx.RequestError:
                return None

        try:
            response = await client.get(f"{base}/models")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ToolkitError("unreachable", f"No answer from {top}", 4) from exc
        except httpx.RequestError as exc:
            raise ToolkitError("backend_error", f"{base}/models did not answer", 6) from exc
        if response.status_code in (401, 403):
            verb = "rejected the API key" if key else "requires an API key: pass --api-key-env"
            raise ToolkitError("auth", f"{top} {verb}", 3)
        entries = listed(body(response))
        if not entries:
            raise ToolkitError("backend_error", f"{base}/models gave no model list", 6)
        metadata = await get(f"{base}/metadata")
        model_type = metadata.get("model_type") if isinstance(metadata, dict) else None
        model_type = model_type if isinstance(model_type, str) and model_type else None
        version = await get(f"{base}/version" if model_type else f"{top}/version")
        spec = await get(f"{top}/openapi.json")
    paths = spec.get("paths") if isinstance(spec, dict) else None
    routes = None
    if isinstance(paths, dict):
        # A server lists its own paths: behind a proxy prefix they still start at /v1.
        routes = {
            path[3:]
            for path, operations in paths.items()
            if path.startswith("/v1/") and isinstance(operations, dict) and "post" in operations
        }
    if isinstance(version, dict):
        version = version.get("version") or version.get("release")
    return {
        "entries": entries,
        "model_type": model_type,
        "version": version if isinstance(version, str) else None,
        "routes": routes,
    }


async def configure(
    runtime: Runtime, url: str, model: str | None, api_key_env: str | None
) -> dict[str, Any]:
    endpoint_url(url)
    key = os.environ.get(api_key_env) if api_key_env else None
    if api_key_env and not key:
        raise ToolkitError("configuration", f"Missing {api_key_env}", 3)
    root, base = urls(url)
    # A full route URL binds only the functions that post to that route.
    match = re.match(r".*?/v1(/.*)?$", httpx.URL(url).path)
    route = (match[1] or "").rstrip("/") if match else ""
    found = await discover(root, base, key)
    ids = [entry["id"] for entry in found["entries"]]
    if (model is None and len(ids) > 1) or (model is not None and model not in ids):
        raise ToolkitError(
            "invalid_input",
            f"Pass --model with one of the models {base} serves: " + ", ".join(ids),
            2,
        )
    model = model or ids[0]
    entry = next(e for e in found["entries"] if e["id"] == model)
    owner = entry.get("owned_by")
    routes = found["routes"]
    # The server's route list names it; without one, the route URL given is all there is.
    known = routes if routes is not None else ({route} if route else set())
    if found["model_type"]:
        name = "nim"
    elif owner == "vllm":
        name = "vllm-omni" if known & MEDIA else "vllm"
    else:
        name = {"tensorrt_llm": "trtllm"}.get(owner, owner) if isinstance(owner, str) else None
    if route:
        if routes is not None and route not in routes:
            raise ToolkitError("invalid_input", f"{base} serves no POST {route}", 2)
        routes = {route}
    elif routes is None and name != "nim":
        raise ToolkitError(
            "invalid_input",
            f"{str(root).rstrip('/')}/openapi.json gives no route list; pass the full route "
            f"URL of each function, such as {base}/chat/completions",
            2,
        )
    bound = functions(name, found["model_type"], routes or set())
    vlm = bound.get("vlm") if not route or ROUTES.get(bound.get("vlm")) == route else None
    generate = {
        a: b for a, b in bound.get("generate", {}).items() if not route or ROUTES[b] == route
    }
    can = capabilities(model)
    skipped = {a: f"{model} cannot run {a}" for a in generate if can.get(a) is False}
    generate = {a: b for a, b in generate.items() if a not in skipped}

    stored = base_url(base)
    # A reference to the key, or null: a function never takes a key set for another server.
    binding = {
        "endpoint": stored,
        "model": model,
        "api_key": {"env": api_key_env} if api_key_env else None,
    }
    snapshot = re.search(r"/snapshots/([0-9a-f]{40})", str(entry.get("root") or ""))
    length = entry.get("max_model_len")
    details = {
        "max_model_len": length if isinstance(length, int) else None,
        "revision": snapshot[1] if snapshot else None,
    }
    server = {"name": name, "version": found["version"], "model_type": found["model_type"]}
    tools = builtin_tools()
    with runtime.locked():
        config = runtime.config()
        actions = runtime.action_settings(tools["generate"])
        block = config.settings.get("generate") or {}
        shared = {k: v for k, v in block.items() if k != "actions"}
        for action in list(generate):
            # A route list does not say what a model runs: it never takes an action from
            # another server unless the model is known to run it or a route URL names it.
            current = shared | (actions.get(action) or {})
            if not (route or name == "nim" or can.get(action)) and held(current, action, stored):
                skipped[action] = (
                    f"{action} stays at {base_url(current['endpoint'])}; pass its full route "
                    "URL to bind it here"
                )
                del generate[action]
        if not vlm and not generate:
            reasons = "; ".join(skipped.values()) or f"no route of {name or 'the server'} matches"
            raise ToolkitError("invalid_input", f"No function to configure at {url}: {reasons}", 2)
        if vlm:
            config.settings.setdefault("vlm", {}).update(binding | {"backend": vlm})
        if generate:
            # Other settings of an action, such as video_url_mode, stay.
            block = config.settings.setdefault("generate", {})
            block["actions"] = actions | {
                a: (actions.get(a) or {}) | binding | {"backend": b} for a, b in generate.items()
            }
        previous = config.servers.get(stored) or {}
        models = previous.get("models") if isinstance(previous.get("models"), dict) else {}
        config.servers[stored] = server | {"models": models | {model: details}}
        runtime.save(config)
    configured = {"vlm": vlm} if vlm else {}
    if generate:
        configured["generate"] = generate
    environment = [
        variable
        for tool in configured
        for field in tools[tool].Settings.model_fields
        if (variable := f"COSMOS_{tool}_{field}".upper()) in os.environ
    ]
    next_action = "Run " + " and ".join(f"cosmos {tool} --check" for tool in configured)
    if environment:
        next_action += f"; {', '.join(environment)} override config.yaml on every call"
    return {
        "base_url": stored,
        "server": server | {"model": model, "models": ids} | details,
        "configured": configured,
        "skipped": skipped,
        "file": str(runtime.config_path),
        "next_action": next_action,
    }


def held(binding: dict[str, Any], action: str, base: str) -> bool:
    """Whether another server is bound to the action, with a model not known unable to run it."""
    endpoint = binding.get("endpoint")
    if not endpoint or base_url(endpoint) == base:
        return False
    return capabilities(binding.get("model")).get(action) is not False


def summary(runtime: Runtime, tool: str) -> str | None:
    """What the config file binds for a tool, for --help: functions, model, server, backend."""
    try:
        config = runtime.config()
        block = config.settings.get(tool) or {}
        shared = {k: v for k, v in block.items() if k != "actions"}
        actions = block.get("actions") or {}
        bindings = {name: shared | own for name, own in actions.items() if isinstance(own, dict)}
        # The actions with no settings of their own use the tool's.
        bindings[""] = shared
        groups: dict[tuple[Any, Any, Any], list[str]] = {}
        for name, bound in bindings.items():
            if bound.get("endpoint"):
                group = (bound.get("model"), bound.get("endpoint"), bound.get("backend"))
                label = name or ("other actions" if actions else "")
                groups.setdefault(group, []).append(label)
        parts = []
        for (model, endpoint, backend), names in groups.items():
            server = config.servers.get(base_url(endpoint)) or {}
            found = " ".join(filter(None, (server.get("name"), server.get("version"))))
            # Never show credentials or query parameters.
            shown = httpx.URL(str(endpoint)).copy_with(userinfo=b"", query=None, fragment=None)
            text = f"{model} at {shown}" + (f" ({found})" if found else "")
            text += f" via {backend}" if backend else ""
            names = [name for name in names if name]
            parts.append((", ".join(names) + ": " if names else "") + text)
        return "; ".join(parts) or None
    except Exception:  # --help renders whatever the file holds
        return None


def configure_command() -> click.Command:
    @click.command("configure")
    @click.option(
        "--endpoint",
        "url",
        required=True,
        help="The server's /v1 base URL, or one function's full route URL",
    )
    @click.option("--model", help="Model ID, when the server lists several")
    @click.option("--api-key-env", help="Environment variable holding the server's API key")
    @click.pass_obj
    def configure_tools(
        runtime: Runtime, url: str, model: str | None, api_key_env: str | None
    ) -> None:
        """Bind a server's functions in config.yaml.

        Reads only the server's metadata routes, never inference: its models, version and
        routes. --endpoint takes its /v1 base URL, or one function's full route URL.
        """
        from .cli import emit

        emit({"ok": True, "result": asyncio.run(configure(runtime, url, model, api_key_env))})

    return configure_tools
