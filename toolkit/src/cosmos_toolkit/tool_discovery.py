# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline, progressive access to tool-owned guidance and packaged examples."""

import json
import re
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

from .contracts import Resource, Tool, ToolkitError
from .deployment_discovery import deployment_matches, validate_applicability
from .runtime import Runtime


def _resource(tool: Tool, resource_id: str) -> Resource:
    if resource_id not in tool.resources:
        raise ToolkitError(
            "not_found", f"No discovery resource {resource_id!r} on {tool.name!r}", 5
        )
    resource = tool.resources[resource_id]
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", resource_id) or not isinstance(resource, Resource):
        raise ToolkitError("plugin_contract", "Invalid discovery resource declaration", 3)
    validate_applicability(resource)
    return resource


def _summary(resource_id: str, resource: Resource) -> dict[str, Any]:
    summary = {
        "id": resource_id,
        "summary": resource.summary,
        "kind": resource.kind,
        "actions": list(resource.actions),
        "media_type": resource.media_type,
    }
    if resource.applicability is not None:
        applicability = resource.applicability
        summary["applies_to"] = {
            key: list(values)
            for key, values in (
                ("models", applicability.models),
                ("engines", applicability.engines),
                ("backends", applicability.backends),
            )
            if values
        }
        if applicability.versions is not None:
            summary["applies_to"]["versions"] = applicability.versions
    return summary


def _bytes(resource: Resource) -> bytes:
    if resource.path is not None:
        path = PurePosixPath(resource.path)
        if (
            resource.content is not None
            or not resource.package
            or path.is_absolute()
            or "\\" in resource.path
            or not path.parts
            or any(part in (".", "..") for part in path.parts)
        ):
            raise ToolkitError("plugin_contract", "Invalid packaged resource path", 3)
        try:
            return files(resource.package).joinpath(*path.parts).read_bytes()
        except (ImportError, OSError, TypeError) as exc:
            raise ToolkitError(
                "plugin_contract", "Cannot read packaged discovery resource", 3
            ) from exc
    if resource.content is None:
        raise ToolkitError("plugin_contract", "Discovery resource has no content", 3)
    if isinstance(resource.content, str):
        return resource.content.encode("utf-8")
    return (json.dumps(resource.content, ensure_ascii=True, indent=2) + "\n").encode("utf-8")


def _export(tool: Tool, resource_id: str, directory: Path) -> list[dict[str, str]]:
    pending = [resource_id]
    payloads: dict[str, tuple[bytes, str]] = {}
    while pending:
        current = pending.pop(0)
        if current in payloads:
            continue
        resource = _resource(tool, current)
        suffix = (
            PurePosixPath(resource.path).suffix
            if resource.path
            else ".json"
            if isinstance(resource.content, dict)
            else ".md"
        )
        payloads[current] = (_bytes(resource), current + suffix)
        pending.extend(resource.related)
    try:
        # A new directory avoids clobbering files or following existing child symlinks.
        directory.mkdir()
    except FileExistsError:
        raise ToolkitError(
            "invalid_input", "Discovery output directory already exists", 2
        ) from None
    except OSError:
        raise ToolkitError("invalid_input", "Cannot create discovery output directory", 2) from None
    exported = []
    try:
        for current, (data, filename) in payloads.items():
            destination = directory / filename
            with destination.open("xb") as stream:
                stream.write(data)
            exported.append({"id": current, "path": str(destination.resolve())})
    except OSError:
        raise ToolkitError("execution", "Cannot write discovery resources", 1) from None
    return exported


def discover_resources(
    tool: Tool,
    *,
    action: str | None = None,
    resource_id: str | None = None,
    output_dir: Path | None = None,
    runtime: Runtime | None = None,
    deployment: bool = False,
) -> dict[str, Any]:
    """List metadata first; load content or export a bundle only on explicit selection."""
    if action is not None and action not in tool.commands():
        raise ToolkitError("not_found", f"No action {action!r} on {tool.name!r}", 5)
    if output_dir is not None and resource_id is None:
        raise ToolkitError("invalid_input", "--output-dir requires --id", 2)
    resources = {}
    for key in tool.resources:
        resource = _resource(tool, key)
        if action is None or not resource.actions or action in resource.actions:
            resources[key] = resource
    result: dict[str, Any] = {
        "tool": tool.name,
        "action": action,
        "available": bool(resources),
    }
    profiles = {key: value for key, value in resources.items() if value.kind == "profile"}
    if (resource_id is None or deployment) and (
        deployment or any(value.kind == "profile" for value in tool.resources.values())
    ):
        result["model_backend"] = {
            "profiles": [_summary(key, value) for key, value in profiles.items()],
            "deployments": [],
            "message": "Use --deployment to match profiles to saved action bindings; no network "
            "or credentials are used. A match is guidance, not runtime validation.",
        }
        if deployment:
            if runtime is None:
                raise ToolkitError("invalid_input", "--deployment requires a runtime", 2)
            result["model_backend"]["deployments"] = deployment_matches(
                runtime, tool, profiles, action
            )
            result["model_backend"]["message"] = (
                "Matched against saved configuration and identity environment overrides only. "
                "Server facts may be stale; --check checks readiness, not generation inputs."
            )
    if resource_id is None:
        result["resources"] = [
            _summary(key, value) for key, value in resources.items() if value.kind != "profile"
        ]
        result["message"] = (
            "Select a resource with --id; use --output-dir to export it and its related files."
            if resources
            else "No extra guidance, templates or assets are associated with this tool or action."
        )
        return result
    resource = _resource(tool, resource_id)
    if resource_id not in resources:
        raise ToolkitError("not_found", "Resource does not apply to the selected action", 5)
    selected = _summary(resource_id, resource)
    selected["notes"] = list(resource.notes)
    selected["related"] = [
        _summary(related, _resource(tool, related)) for related in resource.related
    ]
    if output_dir is not None:
        selected["files"] = _export(tool, resource_id, output_dir)
    elif resource.media_type == "application/json":
        selected["content"] = json.loads(_bytes(resource))
    elif resource.media_type.startswith("text/"):
        selected["content"] = _bytes(resource).decode("utf-8")
    else:
        selected["message"] = "Binary asset: use --output-dir to materialize this resource."
    result["resource"] = selected
    return result
