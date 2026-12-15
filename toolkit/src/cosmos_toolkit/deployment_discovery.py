# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Match documented profiles to saved identities without networking or credentials."""

import os
from typing import Any

import httpx
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import TypeAdapter, ValidationError

from .contracts import Applicability, Resource, Tool, ToolkitError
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


def deployment_matches(
    runtime: Runtime, tool: Tool, profiles: dict[str, Resource], action: str | None
) -> list[dict[str, Any]]:
    """Read one config snapshot; resolve only public identity fields, not full settings."""
    config = runtime.config()
    block = dict(config.settings.get(tool.name, {})) if tool.settings_from_config else {}
    own = runtime.action_settings(tool, config) if tool.settings_from_config else {}
    if "actions" not in tool.Settings.model_fields:
        block.pop("actions", None)
    names = [action] if action is not None else list(tool.commands())
    deployments = []
    prefix = f"COSMOS_{tool.name}_".upper().replace("-", "_")
    for name in names:
        binding = block | own.get(name, {})
        identity: dict[str, Any] = dict.fromkeys(("model", "backend", "engine", "version"))
        endpoint = None
        invalid = []
        for key in ("model", "backend", "endpoint"):
            field = tool.Settings.model_fields.get(key)
            if field is None or secret_type(field.annotation):
                continue
            variable = prefix + key.upper()
            value = (
                _env_value(field.annotation, os.environ[variable])
                if variable in os.environ
                else binding.get(key)
            )
            if value is None:
                continue
            try:
                value = TypeAdapter(field.annotation).validate_python(value)
                if value == "":
                    value = None
            except ValidationError:
                invalid.append(key)
                continue
            if key == "endpoint":
                endpoint = value
            else:
                identity[key] = value
        if endpoint is not None:
            server = config.servers.get(base_url(endpoint)) or {}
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
                identity["model"] = next(iter(models))
            url = httpx.URL(str(endpoint))
            identity["endpoint"] = str(url.copy_with(userinfo=b"", query=None, fragment=None))
        identity |= {
            "action": name,
            "source": "saved_configuration",
            "live_verified": False,
            "profile_match": match_profiles(profiles, identity, name),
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
