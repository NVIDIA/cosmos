# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Narrow harness permissions and explicit instructions for managed sandbox policies."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import ToolkitError
from .runtime import Runtime, atomic_write


def configure(runtime: Runtime, host: str, home: Path, changes: dict) -> list[dict]:
    media = Path(os.environ.get("COSMOS_MEDIA_DIR", str(runtime.home / "media"))).expanduser()
    settings = runtime.config().settings
    domains = set()
    for tool in settings.values():
        for key, value in tool.items():
            if key in {"url", "base_url", "api_base", "endpoint"} and isinstance(value, str):
                parsed = urlsplit(value)
                if parsed.scheme in {"http", "https"} and parsed.hostname:
                    domains.add(parsed.hostname)

    def write(path, text):
        if path not in changes:
            changes[path] = path.read_text() if path.exists() else None
        atomic_write(path, text)

    entries = []
    if host == "claude-code":
        path = home / ".claude" / "settings.json"
        try:
            config = json.loads(path.read_text()) if path.exists() else {}
            allow = config.setdefault("permissions", {}).setdefault("allow", [])
            if not isinstance(allow, list):
                raise ValueError("permissions.allow must be a list")
            for value in ("Bash(cosmos:*)", f"Read(/{media.resolve()}/**)"):
                if value not in allow:
                    allow.append(value)
                entries.append(
                    {
                        "kind": "command" if value.startswith("Bash") else "media",
                        "value": value,
                        "target": str(path),
                        "applied": True,
                    }
                )
            write(path, json.dumps(config, indent=2) + "\n")
        except (ValueError, TypeError, AttributeError) as exc:
            raise ToolkitError(
                "configuration", f"Invalid harness permissions in {path}", 3
            ) from exc
    else:
        path = home / ".codex" / "rules" / "cosmos.rules"
        rule = (
            'prefix_rule(pattern = ["cosmos"], decision = "allow", '
            'justification = "Run installed Cosmos tools")\n'
        )
        existing = path.read_text() if path.exists() else ""
        if rule not in existing:
            write(path, existing.rstrip() + "\n" + rule)
        entries.append(
            {"kind": "command", "value": ["cosmos"], "target": str(path), "applied": True}
        )
        entries.append(
            {
                "kind": "media",
                "value": str(media.resolve()),
                "applied": False,
                "next_action": "Allow reading this media directory in the active sandbox policy",
            }
        )
    # Command approval rules are not a network sandbox configuration. Never replace
    # a managed policy with unrestricted network access or assume WebFetch covers SDK traffic.
    entries.append(
        {
            "kind": "network",
            "value": sorted(domains),
            "applied": False,
            "next_action": "Allow only these endpoint hosts in the active sandbox network policy",
        }
    )
    return entries
