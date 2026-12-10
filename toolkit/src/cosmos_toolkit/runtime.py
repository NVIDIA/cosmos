# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Explicit state, settings precedence, atomic writes, and serialized management operations."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, Field, SecretBytes, SecretStr, ValidationError

from .contracts import Tool, ToolkitError


class PluginState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disabled: bool = False
    source: str | None = None
    commit: str | None = None
    distribution: str | None = None


class JobStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str | None = None


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    catalog: str | None = None
    jobstore: JobStoreConfig = Field(default_factory=JobStoreConfig)
    plugins: dict[str, PluginState] = Field(default_factory=dict)
    settings: dict[str, dict[str, Any]] = Field(default_factory=dict)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def environment_value(annotation: Any, raw: str) -> Any:
    """Use identical environment parsing at submission and runner restoration."""
    text_types = (str, SecretStr, SecretBytes)
    if annotation in text_types or any(t in text_types for t in get_args(annotation)):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


class Runtime:
    def __init__(self, home: Path | None = None, catalog: str | None = None):
        self.home = home or Path(os.environ.get("COSMOS_HOME", "~/.cosmos")).expanduser()
        self.catalog_override = catalog

    @property
    def jobstore(self):
        from .jobs import JobStore

        if not hasattr(self, "_jobstore"):
            configured = os.environ.get("COSMOS_JOBSTORE_PATH") or self.config().jobstore.path
            self._jobstore = JobStore(
                Path(configured).expanduser() if configured else self.home / "jobs.sqlite3"
            )
        return self._jobstore

    def snapshot_settings(self, tool: Tool, bound: BaseModel) -> dict[str, Any]:
        from .dispatch import public, secret_type

        snapshot = public(bound)
        for name, field in tool.Settings.model_fields.items():
            if secret_type(field.annotation):
                variable = f"COSMOS_{tool.name}_{name}".upper().replace("-", "_")
                source = "env" if variable in os.environ else "config"
                snapshot[name] = {"$cosmos_secret": {"field": name, "source": source}}
        return snapshot

    def restore_settings(self, tool: Tool, snapshot: dict[str, Any]) -> BaseModel:
        from .dispatch import secret_type

        values = dict(snapshot)
        # Resolve only secret fields from their original source; all other values are frozen.
        for name, field in tool.Settings.model_fields.items():
            if not secret_type(field.annotation):
                continue
            ref = values[name]["$cosmos_secret"]
            variable = f"COSMOS_{tool.name}_{name}".upper().replace("-", "_")
            if ref["source"] == "env":
                if variable not in os.environ:
                    raise ToolkitError("configuration", f"Missing secret reference {variable}", 3)
                values[name] = environment_value(
                    tool.Settings.model_fields[name].annotation, os.environ[variable]
                )
            else:
                configured = self.config().settings.get(tool.name, {})
                if name in configured:
                    values[name] = configured[name]
                else:
                    values.pop(name)
        try:
            return tool.Settings.model_validate(values, by_name=True, by_alias=False)
        except ValidationError as exc:
            raise ToolkitError(
                "configuration", "Cannot resolve submitted settings snapshot", 3
            ) from exc

    @property
    def config_path(self) -> Path:
        return self.home / "config.json"

    def config(self) -> Config:
        try:
            return Config.model_validate_json(self.config_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Config()
        except (OSError, ValueError) as exc:
            raise ToolkitError("configuration", f"Cannot read {self.config_path}", 3) from exc

    def save(self, config: Config) -> None:
        try:
            atomic_write(self.config_path, config.model_dump_json(indent=2) + "\n")
        except OSError as exc:
            raise ToolkitError("configuration", f"Cannot write {self.config_path}", 3) from exc

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """A crashed writer releases its lock; competing writers fail instead of waiting."""
        try:
            self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
            stream = (self.home / "management.lock").open("a", encoding="utf-8")
        except OSError as exc:
            raise ToolkitError(
                "configuration", "Cannot open the plugin management lock", 3
            ) from exc
        with stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ToolkitError(
                    "busy", "Another plugin management command is running", 3
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def settings(self, tool: Tool, overrides: dict[str, Any]) -> BaseModel:
        values = (
            dict(self.config().settings.get(tool.name, {})) if tool.settings_from_config else {}
        )
        for field in tool.Settings.model_fields:
            variable = f"COSMOS_{tool.name}_{field}".upper().replace("-", "_")
            if variable in os.environ:
                values[field] = environment_value(
                    tool.Settings.model_fields[field].annotation, os.environ[variable]
                )
        values.update(overrides)
        if set(values) - tool.Settings.model_fields.keys():
            raise ToolkitError("configuration", f"Unknown settings for {tool.name!r}", 3)
        try:
            return tool.Settings.model_validate(values, by_name=True, by_alias=False)
        except ValidationError as exc:
            # ValidationError strings may contain raw credentials.
            fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
            raise ToolkitError("configuration", f"Invalid settings fields: {fields}", 3) from exc
