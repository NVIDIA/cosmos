# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""What a model endpoint says about itself, and what its model can do.

Readiness checks and jobs read only the endpoint's metadata routes, never inference.
The server is a best guess: vLLM and vLLM-Omni answer alike, and a gateway can hide both.
"""

import re
from typing import Any

import httpx
from pydantic import SecretStr

from .contracts import Context, ToolkitError
from .generate_http import endpoint_headers

# Generate actions each Cosmos3 checkpoint serves, from the generate-media recipe
# (skills/cosmos3-inference-generate-media). No Cosmos3 checkpoint edits images: vLLM-Omni
# serves the edit route and fails inside it (HTTP 500). Unlisted actions are tried as before.
_COSMOS3 = {
    "nano": ("text2image", "predict", "image2video"),
    "super": ("text2image", "predict", "image2video"),
    "super-text2image-4step": ("text2image",),
    "super-image2video-4step": ("image2video",),
    "edge": ("text2image",),
}
_RECORDED = ("name", "version", "model", "served", "max_model_len", "revision")


def capabilities(model: str | None) -> dict[str, bool]:
    """Known generate actions of a served model ID: True documented, False impossible."""
    match = re.fullmatch(r"(?:.*/)?cosmos-?3(?:-(.+?))?(?:-fp8)?", model or "", re.IGNORECASE)
    if not match:
        return {}
    modes = _COSMOS3.get((match[1] or "").lower(), ())
    return {action: True for action in modes} | {"image-edit": False}


def refuse_unsupported(model: str | None, action: str) -> None:
    if capabilities(model).get(action) is False:
        raise ToolkitError(
            "invalid_input",
            f"{model} cannot edit images (no Cosmos3 checkpoint can); "
            "set --endpoint and --model to an image editing deployment",
            2,
        )


def _urls(endpoint: object) -> tuple[httpx.URL, httpx.URL]:
    """The server root and the /v1 base of a base URL, a full route URL or a NIM /v1/infer URL."""
    url = httpx.URL(str(endpoint))
    match = re.match(r"(.*?)/v1(?:/|$)", url.path)
    prefix = match[1] if match else url.path.rstrip("/")
    root = url.copy_with(path=prefix or "/", query=None, fragment=None)
    return root, root.copy_with(path=prefix + "/v1")


async def _json(client: httpx.AsyncClient, url: str) -> Any:
    response = await client.get(url)
    if not response.is_success:
        return None
    try:
        return response.json()
    except ValueError:
        return None


async def describe(
    endpoint: object, api_key: SecretStr | None, model: str | None, *, timeout: float = 5.0
) -> dict[str, Any]:
    """Read /v1/models, then a NIM's /v1/metadata and /v1/version, or vLLM's /version."""
    root, base = _urls(endpoint)
    info: dict[str, Any] = {
        "url": str(root.copy_with(userinfo=b"")).rstrip("/"),
        "reachable": True,
        "name": None,
        "version": None,
        "model": model,
        "models": None,
        "served": None,
        "max_model_len": None,
        "revision": None,
    }
    headers = endpoint_headers("application/json", api_key)
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        try:
            listed = await _json(client, f"{base}/models")
            metadata = await _json(client, f"{base}/metadata")
            if isinstance(metadata, dict):
                info["name"] = "nim"
                version = await _json(client, f"{base}/version")
            else:
                version = await _json(client, f"{str(root).rstrip('/')}/version")
        except (httpx.ConnectError, httpx.ConnectTimeout):
            info["reachable"] = False
            return info
        except httpx.RequestError:
            info["reachable"] = None
            return info
    entries = listed.get("data") if isinstance(listed, dict) else None
    entries = [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    ids = [e["id"] for e in entries if isinstance(e.get("id"), str)]
    if ids:
        info["models"] = ids
        if model is None and len(ids) == 1:
            # The NIM backend leaves the model to the server; one listed model is the one served.
            info["model"] = ids[0]
        info["served"] = info["model"] in ids
    entry = next((e for e in entries if e.get("id") == info["model"]), {})
    if isinstance(entry.get("max_model_len"), int):
        info["max_model_len"] = entry["max_model_len"]
    snapshot = re.search(r"/snapshots/([0-9a-f]{40})", str(entry.get("root") or ""))
    info["revision"] = snapshot[1] if snapshot else None
    if isinstance(version, dict):
        found = version.get("version") or version.get("release")
        info["version"] = found if isinstance(found, str) else None
        info["name"] = info["name"] or ("vllm" if info["version"] else None)
    if info["name"] is None and any(e.get("owned_by") == "vllm" for e in entries):
        info["name"] = "vllm"
    return info


async def record(ctx: Context, endpoint: object, api_key: SecretStr | None, model: str | None):
    """Store in the job what the endpoint says it runs, so a result names its server."""
    info = await describe(endpoint, api_key, model)
    ctx.observe("server", {key: info[key] for key in _RECORDED}, "server")


def report(
    ctx: Context,
    tool: str,
    settings: Any,
    info: dict[str, Any],
    capabilities: dict[str, bool],
    source: str | None,
    backend: dict[str, Any],
    suggested: str | None,
) -> dict[str, Any]:
    """The readiness details: the server, blockers, and the settings as a config block to paste."""
    file = str(ctx.runtime.config_path)
    blockers = []
    if info["reachable"] is False:
        blockers.append(
            {
                "code": "unreachable",
                "message": f"No answer from {info['url']}",
                "next_action": f"Start the server, or set settings.{tool}.endpoint in {file}",
            }
        )
    elif info["served"] is False:
        blockers.append(
            {
                "code": "configuration",
                "message": f"The endpoint does not serve {info['model']}",
                "next_action": f"Set settings.{tool}.model in {file} to one of: "
                + ", ".join(info["models"]),
            }
        )
    values = {"endpoint": str(settings.endpoint), "model": settings.model, "backend": suggested}
    return {
        "capabilities": capabilities,
        "capability_source": source,
        "blockers": blockers,
        "server": {key: value for key, value in info.items() if key != "models"},
        "backend": backend,
        "config": {
            "file": file,
            "block": {"settings": {tool: {k: v for k, v in values.items() if v is not None}}},
            "precedence": f"flags, then COSMOS_{tool.upper()}_<FIELD>, then the file",
        },
    }
