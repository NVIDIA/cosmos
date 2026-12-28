# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""What a model endpoint serves, what its model can do, and the server `cosmos configure` found.

Readiness checks read the endpoint's /v1/models, never inference. Jobs send nothing for this:
they record what `cosmos configure` stored for their endpoint.
"""

import re
from typing import Any

import httpx
from pydantic import SecretStr

from .contracts import Context, ToolkitError
from .generate_http import endpoint_headers
from .http_client import async_client
from .runtime import Runtime

# Generate actions each Cosmos3 checkpoint runs, from the workflow table (Super, Nano, Edge) and
# the single-purpose checkpoints in docs/reference/models.md; the other actions of a listed
# checkpoint are False. Two Edge actions stay unknown: Edge predicts from text only, which True
# cannot say, and models.md marks its text-to-image unsupported while the generate-media recipe
# runs it. No Cosmos3 checkpoint edits images: vLLM-Omni serves the edit route and fails inside
# it (HTTP 500). Unknown actions are tried as before.
_COSMOS3 = {
    "nano": ("text2image", "predict", "image2video", "transfer"),
    "super": ("text2image", "predict", "image2video", "transfer"),
    "edge": ("image2video",),
    "super-text2image": ("text2image",),
    "super-text2image-4step": ("text2image",),
    "super-image2video": ("image2video",),
    "super-image2video-4step": ("image2video",),
}
_UNKNOWN = {"edge": ("text2image", "predict")}
ACTIONS = ("text2image", "predict", "image2video", "transfer", "image-edit")


def capabilities(model: str | None) -> dict[str, bool]:
    """Generate actions of a served model ID: True it runs them, False it does not; else unknown."""
    # The name is the last path segment: /data/cosmos3-eval/Qwen-Image-Edit is not Cosmos3.
    name = (model or "").rstrip("/")
    match = re.fullmatch(r"(?:.*/)?cosmos-?3(?:-([^/]+?))?(?:-fp8)?", name, re.IGNORECASE)
    if not match:
        return {}
    mode = (match[1] or "").lower()
    if mode not in _COSMOS3:
        return {"image-edit": False}
    unknown = _UNKNOWN.get(mode, ())
    return {action: action in _COSMOS3[mode] for action in ACTIONS if action not in unknown}


def refuse_unsupported(model: str | None, action: str) -> None:
    if capabilities(model).get(action) is False:
        raise ToolkitError(
            "invalid_input",
            f"{model} cannot edit images (no Cosmos3 checkpoint can); "
            "set --endpoint and --model to an image editing deployment",
            2,
        )


def urls(endpoint: object) -> tuple[httpx.URL, httpx.URL]:
    """The server root and the /v1 base of a base URL, a full route URL or a server root."""
    url = httpx.URL(str(endpoint))
    match = re.match(r"(.*?)/v1(?:/|$)", url.path)
    prefix = match[1] if match else url.path.rstrip("/")
    root = url.copy_with(path=prefix or "/", query=None, fragment=None)
    return root, root.copy_with(path=prefix + "/v1")


def base_url(endpoint: object) -> str:
    """The /v1 base without credentials: the key under which configure stores a server."""
    return str(urls(endpoint)[1].copy_with(userinfo=b""))


def body(response: httpx.Response) -> Any:
    """The JSON a metadata route answered, or None."""
    if not response.is_success:
        return None
    try:
        return response.json()
    except ValueError:
        return None


def listed(answer: Any) -> list[dict[str, Any]]:
    """The model entries of a /v1/models answer that carry an ID."""
    entries = answer.get("data") if isinstance(answer, dict) else None
    if not isinstance(entries, list):
        return []
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str)]


async def describe(
    endpoint: object, api_key: SecretStr | None, model: str | None, *, timeout: float = 5.0
) -> dict[str, Any]:
    """Read /v1/models: does the server answer, take the key and serve the model?

    Pass model=None when requests name no model (the nim backend): one listed model is then
    the one served.
    """
    root, base = urls(endpoint)
    info: dict[str, Any] = {
        "url": str(root.copy_with(userinfo=b"")).rstrip("/"),
        "reachable": True,
        "key_rejected": False,
        "model": model,
        "models": None,
        "served": None,
        "max_model_len": None,
    }
    headers = endpoint_headers("application/json", api_key)
    # The endpoint's query goes with the request, as with calls: a gateway may route by it.
    query = httpx.URL(str(endpoint)).query or None
    async with async_client(timeout=timeout, headers=headers) as client:
        try:
            response = await client.get(httpx.URL(f"{base}/models").copy_with(query=query))
        except (httpx.ConnectError, httpx.ConnectTimeout):
            info["reachable"] = False
            return info
        except httpx.RequestError:
            info["reachable"] = None
            return info
    if response.status_code in (401, 403):
        info["key_rejected"] = True
        return info
    entries = listed(body(response))
    if entries:
        info["models"] = [e["id"] for e in entries]
        if model is None and len(entries) == 1:
            info["model"] = entries[0]["id"]
        if info["model"] is not None:
            info["served"] = info["model"] in info["models"]
    entry = next((e for e in entries if e["id"] == info["model"]), {})
    if isinstance(entry.get("max_model_len"), int):
        info["max_model_len"] = entry["max_model_len"]
    return info


def stored(runtime: Runtime, endpoint: object) -> dict[str, Any]:
    """What `cosmos configure` stored for the server at this endpoint, or {}."""
    try:
        return runtime.config().servers.get(base_url(endpoint)) or {}
    except ToolkitError:
        return {}


def record(ctx: Context, endpoint: object, model: str | None) -> None:
    """Store in the job the server `cosmos configure` found at this endpoint; sends nothing."""
    server = stored(ctx.runtime, endpoint)
    if not server:
        return
    models = server.get("models") if isinstance(server.get("models"), dict) else {}
    if model is None and len(models) == 1:
        model = next(iter(models))
    entry = models.get(model) if isinstance(models.get(model), dict) else {}
    data = {
        "name": server.get("name"),
        "version": server.get("version"),
        "model": model,
        # configure stores the models it bound; another model's state is unknown.
        "served": True if model in models else None,
        "max_model_len": entry.get("max_model_len"),
        "revision": entry.get("revision"),
    }
    ctx.observe("server", data, "server")


def report(
    ctx: Context, tool: str, settings: Any, info: dict[str, Any], capabilities: dict[str, bool]
) -> dict[str, Any]:
    """The status of one configured binding: its blockers, and its server as configure found it."""
    file = str(ctx.runtime.config_path)
    env = f"COSMOS_{tool}".upper().replace("-", "_")
    overrides = f"flags and {env}_<FIELD> override the file"
    configure = "run cosmos configure --endpoint with the server's URL; " + overrides
    # Never report credentials or query parameters.
    url = httpx.URL(str(settings.endpoint)).copy_with(userinfo=b"", query=None, fragment=None)
    blockers = []
    # Calls add their route only to a /v1 base and post to any other URL as given. A server
    # root is no route, and a path under whose /v1 models are listed is a prefix, not a route.
    if not re.search(r"/v1(?:/|$)", url.path) and (not url.path.strip("/") or info["models"]):
        base = f"{str(url).rstrip('/')}/v1"
        blockers.append(
            {
                "code": "configuration",
                "message": f"{url} has no /v1; calls post to it as given",
                "next_action": f"Run cosmos configure --endpoint {base}, or set the endpoint "
                f"in {file} to {base}; " + overrides,
            }
        )
    if info["reachable"] is False:
        blockers.append(
            {
                "code": "unreachable",
                "message": f"No answer from {info['url']}",
                "next_action": "Start the server, or " + configure,
            }
        )
    elif info["key_rejected"]:
        verb = "rejected the API key" if settings.api_key else "requires an API key"
        blockers.append(
            {
                "code": "auth",
                "message": f"{info['url']} {verb}",
                "next_action": f"Run cosmos configure --endpoint {url} --api-key-env NAME with "
                f'the key in NAME, or set api_key in {file} as {{"env": "NAME"}} or '
                f'{{"file": "PATH"}} with the endpoint beside it; {env}_API_KEY sets one key for '
                "every function",
            }
        )
    elif not info["models"]:
        blockers.append(
            {
                "code": "backend_error",
                "message": f"{info['url']}/v1/models gave no model list",
                "next_action": "Check that the server is up and answers /v1/models, or "
                + configure,
            }
        )
    elif info["served"] is False:
        blockers.append(
            {
                "code": "configuration",
                "message": f"The endpoint does not serve {info['model']}",
                "next_action": f"Set the model in {file} to one of: "
                + ", ".join(info["models"])
                + "; "
                + overrides,
            }
        )
    server = stored(ctx.runtime, settings.endpoint)
    status = {key: info[key] for key in ("url", "reachable", "served", "max_model_len")}
    return {
        "capabilities": capabilities,
        "blockers": blockers,
        "endpoint": str(url),
        "model": info["model"],
        "backend": settings.backend,
        "server": {"name": server.get("name"), "version": server.get("version")} | status,
    }
