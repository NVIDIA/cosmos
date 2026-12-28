# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Match documented profiles to saved identities without networking or credentials."""

import os
from pathlib import PurePath
from typing import Any

import httpx
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import AnyUrl, TypeAdapter

from .contracts import Applicability, Resource, Tool, ToolkitError
from .discovery import ExternalGuidance
from .endpoint_info import base_url
from .runtime import Runtime, _env_value, secret_type


def validate_applicability(resource: Resource) -> None:
    applicability = resource.applicability
    if applicability is None:
        if resource.kind == "profile":
            raise ToolkitError("plugin_contract", "A profile requires applicability metadata", 3)
        return
    if not isinstance(applicability, Applicability):
        raise ToolkitError("plugin_contract", "Invalid resource applicability", 3)
    for values in (applicability.models, applicability.engines, applicability.backends):
        if not isinstance(values, tuple) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ToolkitError("plugin_contract", "Invalid resource applicability identities", 3)
    if applicability.versions is not None:
        try:
            SpecifierSet(applicability.versions)
        except (InvalidSpecifier, TypeError):
            raise ToolkitError("plugin_contract", "Invalid profile version constraint", 3) from None


def match_profiles(
    profiles: dict[str, Resource], identity: dict[str, Any], action: str
) -> dict[str, Any]:
    """Unknown required facts produce candidates, never exact matches."""
    matched = []
    candidates = []
    for resource_id, resource in profiles.items():
        if resource.actions and action not in resource.actions:
            continue
        applicability = resource.applicability
        if applicability is None:
            continue
        basis = []
        missing = []
        excluded = False
        for key, allowed in (
            ("model", applicability.models),
            ("engine", applicability.engines),
            ("backend", applicability.backends),
        ):
            if not allowed:
                continue
            value = identity.get(key)
            if value is None:
                missing.append(key)
            elif value not in allowed:
                excluded = True
                break
            else:
                basis.append(key)
        if excluded:
            continue
        if applicability.versions is not None:
            try:
                version = Version(identity.get("version") or "")
            except InvalidVersion:
                missing.append("version")
            else:
                if version not in SpecifierSet(applicability.versions):
                    continue
                basis.append("version")
        entry = {"id": resource_id, "basis": basis}
        if missing:
            candidates.append(entry | {"missing": missing})
        else:
            matched.append(entry)
    status = (
        "ambiguous"
        if len(matched) > 1
        else "matched"
        if matched
        else "partial"
        if candidates
        else "none"
    )
    return {
        "status": status,
        "ids": [entry["id"] for entry in matched],
        "matches": matched,
        "candidates": candidates,
    }


def _endpoint(value: Any) -> httpx.URL:
    if not isinstance(value, (str, AnyUrl, httpx.URL)):
        raise ValueError("Expected an endpoint URL")
    url = httpx.URL(str(value))
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("Expected an HTTP(S) endpoint URL")
    return url


def deployment_matches(
    runtime: Runtime,
    tool: Tool | ExternalGuidance,
    profiles: dict[str, Resource],
    action: str | None,
) -> list[dict[str, Any]]:
    """Read one config snapshot; resolve only public identity fields, not full settings."""
    config = runtime.config()
    if isinstance(tool, ExternalGuidance):
        block = dict(config.settings.get(tool.name, {}))
        saved_actions = block.get("actions")
        own = {}
        # A mapping of action names to settings can also be a plugin-owned field.
        if (
            not tool.metadata.actions_is_setting
            and isinstance(saved_actions, dict)
            and all(
                isinstance(name, str) and name and (value is None or isinstance(value, dict))
                for name, value in saved_actions.items()
            )
        ):
            own = saved_actions
        annotations = dict.fromkeys(tool.metadata.identity_fields, str)
        actions = tool.metadata.actions
        if actions is None:
            actions = tuple(
                dict.fromkeys(
                    [name for resource in tool.resources.values() for name in resource.actions]
                    + list(own)
                )
            )
        actions = actions or ("",)
    else:
        block = dict(config.settings.get(tool.name, {})) if tool.settings_from_config else {}
        own = runtime.action_settings(tool, config) if tool.settings_from_config else {}
        if "actions" not in tool.Settings.model_fields:
            block.pop("actions", None)
        annotations = {
            key: field.annotation
            for key, field in tool.Settings.model_fields.items()
            if key in {"model", "backend", "endpoint"} and not secret_type(field.annotation)
        }
        actions = tuple(tool.commands())
    names = [action] if action is not None else actions
    deployments = []
    prefix = f"COSMOS_{tool.name}_".upper().replace("-", "_")
    for name in names:
        binding = block | (own.get(name) or {})
        identity: dict[str, Any] = dict.fromkeys(("model", "backend", "engine", "version"))
        endpoint = None
        invalid = []
        for key in ("backend", "model", "endpoint"):
            # Generate's NIM request does not send a model setting.
            if key == "model" and tool.name == "generate" and identity["backend"] == "nim":
                continue
            annotation = annotations.get(key)
            if annotation is None:
                continue
            variable = prefix + key.upper()
            value = (
                _env_value(annotation, os.environ[variable])
                if variable in os.environ
                else binding.get(key)
            )
            if value is None:
                continue
            try:
                value = TypeAdapter(annotation).validate_python(value)
                if value is None or value == "":
                    continue
                if key == "endpoint":
                    endpoint = _endpoint(value)
                elif isinstance(value, str):
                    identity[key] = value
                elif key == "model" and isinstance(value, PurePath):
                    identity[key] = str(value)
                else:
                    invalid.append(key)
            except (ValueError, httpx.InvalidURL):
                invalid.append(key)
        if endpoint is not None:
            # Configure's saved key cannot identify an endpoint selected by a query.
            server = (
                (config.servers.get(base_url(endpoint)) or {})
                if b"?" not in endpoint.raw_path
                else {}
            )
            for source, target in (("name", "engine"), ("version", "version")):
                value = server.get(source)
                if isinstance(value, str) and value:
                    identity[target] = value
            models = server.get("models")
            if (
                identity["model"] is None
                and identity["backend"] == "nim"
                and isinstance(models, dict)
                and len(models) == 1
            ):
                model = next(iter(models))
                if isinstance(model, str) and model:
                    identity["model"] = model
            identity["endpoint"] = str(endpoint.copy_with(userinfo=b"", query=None, fragment=None))
        # A generic /version can report vLLM core on an Omni deployment.
        match_identity = identity
        if identity["engine"] in (None, "vllm-omni"):
            match_identity = identity | {"version": None}
        identity |= {
            "action": name,
            "source": "saved_configuration",
            "live_verified": False,
            "profile_match": match_profiles(profiles, match_identity, name),
        }
        if invalid:
            identity["invalid_identity_fields"] = invalid
            identity["profile_match"] = {
                "status": "partial",
                "ids": [],
                "matches": [],
                "candidates": [],
            }
        deployments.append(identity)
    return deployments
