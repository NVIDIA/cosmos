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

# Generate actions each Cosmos3 checkpoint supports, from the workflow table and example
# checkpoints in docs/reference/models.md. Two Edge actions stay unlisted: Edge predicts from
# text only, which True cannot say, and models.md marks its text-to-image unsupported while
# the generate-media recipe runs it. No Cosmos3 checkpoint edits images: vLLM-Omni serves the
# edit route and fails inside it (HTTP 500). Unlisted actions are tried as before.
_COSMOS3 = {
    "nano": ("text2image", "predict", "image2video", "transfer"),
    "super": ("text2image", "predict", "image2video", "transfer"),
    "edge": ("image2video",),
    "super-text2image": ("text2image",),
    "super-text2image-4step": ("text2image",),
    "super-image2video": ("image2video",),
    "super-image2video-4step": ("image2video",),
}
_RECORDED = ("name", "version", "model", "served", "max_model_len", "revision")


def capabilities(model: str | None) -> dict[str, bool]:
    """Known generate actions of a served model ID: True documented, False impossible."""
    # The name is the last path segment: /data/cosmos3-eval/Qwen-Image-Edit is not Cosmos3.
    name = (model or "").rstrip("/")
    match = re.fullmatch(r"(?:.*/)?cosmos-?3(?:-([^/]+?))?(?:-fp8)?", name, re.IGNORECASE)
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


def _body(response: httpx.Response) -> Any:
    """The JSON a metadata route answered, or None."""
    if not response.is_success:
        return None
    try:
        return response.json()
    except ValueError:
        return None


async def _get(client: httpx.AsyncClient, url: str) -> Any:
    """A later metadata route: if it fails, what the earlier routes said still stands."""
    try:
        return _body(await client.get(url))
    except httpx.RequestError:
        return None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


async def describe(
    endpoint: object, api_key: SecretStr | None, model: str | None, *, timeout: float = 5.0
) -> dict[str, Any]:
    """Read /v1/models and /v1/metadata, then a NIM's /v1/version or another server's /version.

    Pass model=None when requests name no model (the nim backend): one listed model is then
    the one served. The server's name is nim when /v1/metadata gives a model_type, else the
    owned_by of its models.
    """
    root, base = _urls(endpoint)
    host = str(root).rstrip("/")
    info: dict[str, Any] = {
        "url": str(root.copy_with(userinfo=b"")).rstrip("/"),
        "reachable": True,
        "key_rejected": False,
        "name": None,
        "version": None,
        "model": model,
        "models": None,
        "served": None,
        "max_model_len": None,
        "revision": None,
        "model_type": None,
    }
    headers = endpoint_headers("application/json", api_key)
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        try:
            response = await client.get(f"{base}/models")
        except (httpx.ConnectError, httpx.ConnectTimeout):
            info["reachable"] = False
            return info
        except httpx.RequestError:
            info["reachable"] = None
            return info
        if response.status_code in (401, 403):
            info["key_rejected"] = True
            return info
        listed = _body(response)
        entries = listed.get("data") if isinstance(listed, dict) else None
        entries = [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
        ids = [e["id"] for e in entries if isinstance(e.get("id"), str)]
        if ids:
            info["models"] = ids
            if model is None and len(ids) == 1:
                info["model"] = ids[0]
            if info["model"] is not None:
                info["served"] = info["model"] in ids
        found = [e for e in entries if info["model"] and e.get("id") == info["model"]]
        entry = found[0] if found else {}
        info["name"] = _text((entry or (entries[0] if entries else {})).get("owned_by"))
        metadata = await _get(client, f"{base}/metadata")
        # A NIM says which kind it is, whatever its models' owned_by; other metadata does not.
        if isinstance(metadata, dict) and _text(metadata.get("model_type")):
            info["name"] = "nim"
            info["model_type"] = metadata["model_type"]
            version = await _get(client, f"{base}/version")
        else:
            version = await _get(client, f"{host}/version")
    if isinstance(entry.get("max_model_len"), int):
        info["max_model_len"] = entry["max_model_len"]
    snapshot = re.search(r"/snapshots/([0-9a-f]{40})", str(entry.get("root") or ""))
    info["revision"] = snapshot[1] if snapshot else None
    if isinstance(version, dict):
        info["version"] = _text(version.get("version") or version.get("release"))
    return info


async def record(ctx: Context, endpoint: object, api_key: SecretStr | None, model: str | None):
    """Store in the job what the endpoint says it runs, so a result names its server.

    Best-effort: a metadata failure never fails the job; the request itself reports a bad
    endpoint.
    """
    try:
        info = await describe(endpoint, api_key, model)
    except Exception:
        return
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
    *,
    nim: str | None = None,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """The readiness details: the server, blockers, and the settings as a config block to merge.

    nim is the NIM model_type the tool needs; endpoint replaces the configured one in the block.
    """
    file = str(ctx.runtime.config_path)
    env = f"COSMOS_{tool}".upper().replace("-", "_")
    overrides = f"flags and {env}_<FIELD> override the file"
    # The block never carries credentials or query parameters; setup refuses both in endpoints.
    url = httpx.URL(str(settings.endpoint)).copy_with(userinfo=b"", query=None, fragment=None)
    blockers = []
    # Calls add their route only to a /v1 base and post to any other URL as given. A server
    # root is no route, and a path under whose /v1 models are listed is a prefix, not a route.
    if not re.search(r"/v1(?:/|$)", url.path) and (not url.path.strip("/") or info["models"]):
        endpoint = endpoint or f"{str(url).rstrip('/')}/v1"
        blockers.append(
            {
                "code": "configuration",
                "message": f"{url} has no /v1; calls post to it as given",
                "next_action": f"Set settings.{tool}.endpoint in {file} to its /v1 base, "
                f"{endpoint}; " + overrides,
            }
        )
    if info["reachable"] is False:
        blockers.append(
            {
                "code": "unreachable",
                "message": f"No answer from {info['url']}",
                "next_action": f"Start the server, or set settings.{tool}.endpoint in {file}; "
                + overrides,
            }
        )
    elif info["key_rejected"]:
        verb = "rejected the API key" if settings.api_key else "requires an API key"
        blockers.append(
            {
                "code": "auth",
                "message": f"{info['url']} {verb}",
                "next_action": f"Set {env}_API_KEY, or settings.{tool}.api_key in {file} as "
                '{"env": "NAME"} or {"file": "PATH"}; ' + overrides,
            }
        )
    elif not info["models"]:
        blockers.append(
            {
                "code": "backend_error",
                "message": f"{info['url']}/v1/models gave no model list",
                "next_action": "Check that the server is up and answers /v1/models, or set "
                f"settings.{tool}.endpoint in {file}; " + overrides,
            }
        )
    elif nim and info["model_type"] not in (None, nim):
        blockers.append(
            {
                "code": "configuration",
                "message": f"The endpoint is a {info['model_type']} NIM; {tool} needs a {nim} NIM",
                "next_action": f"Set settings.{tool}.endpoint in {file} to a {nim} NIM; "
                + overrides,
            }
        )
    elif info["served"] is False:
        blockers.append(
            {
                "code": "configuration",
                "message": f"The endpoint does not serve {info['model']}",
                "next_action": f"Set settings.{tool}.model in {file} to one of: "
                + ", ".join(info["models"])
                + "; "
                + overrides,
            }
        )
    values = {"endpoint": endpoint or str(url), "model": settings.model, "backend": suggested}
    return {
        "capabilities": capabilities,
        "capability_source": source,
        "blockers": blockers,
        "server": {key: value for key, value in info.items() if key != "models"},
        "backend": backend,
        "config": {
            "file": file,
            "block": {"settings": {tool: {k: v for k, v in values.items() if v is not None}}},
            "precedence": f"flags, then {env}_<FIELD>, then the file",
        },
    }
