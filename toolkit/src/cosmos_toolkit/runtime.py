# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Explicit state, settings precedence, atomic writes, and serialized management operations."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, BinaryIO, Union, get_args, get_origin

import httpx
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretBytes,
    SecretStr,
    TypeAdapter,
    ValidationError,
)

from .contracts import Tool, ToolkitError
from .job_urls import redact_credentials, signed_endpoint


class PluginState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disabled: bool = False
    source: str | None = None
    commit: str | None = None
    distribution: str | None = None


class MediaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dir: Path | None = None


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    catalog: str | None = None
    endpoints: dict[str, dict[str, Any]] = Field(default_factory=dict)
    media: MediaConfig = Field(default_factory=MediaConfig)
    plugins: dict[str, PluginState] = Field(default_factory=dict)
    # What `cosmos configure` read from each server, by /v1 base URL; --help and jobs show it.
    servers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    settings: dict[str, dict[str, Any]] = Field(default_factory=dict)


@contextlib.contextmanager
def atomic_writer(path: Path) -> Iterator[BinaryIO]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_write(path: Path, text: str) -> None:
    with atomic_writer(path) as stream:
        stream.write(text.encode("utf-8"))


def secret_type(annotation: Any, seen: frozenset[type] = frozenset()) -> bool:
    if annotation in (SecretStr, SecretBytes):
        return True
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation not in seen and any(
            secret_type(f.annotation, seen | {annotation}) for f in annotation.model_fields.values()
        )
    return any(secret_type(arg, seen) for arg in get_args(annotation))


def _config_value(annotation: Any, value: Any, *, read: bool) -> Any:
    """Resolve references only where the settings type declares a secret."""
    if value is None or not secret_type(annotation):
        return value
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _config_value(args[0], value, read=read)
    if origin in (Union, UnionType):
        for member in args:
            if secret_type(member):
                value = _config_value(member, value, read=read)
                if not isinstance(value, (dict, list)):
                    break
        return value
    if annotation is SecretStr or annotation is SecretBytes:
        if not isinstance(value, dict) or set(value) not in ({"env"}, {"file"}):
            raise ToolkitError(
                "configuration", "Secret settings require an env or file reference", 3
            )
        kind, source = next(iter(value.items()))
        if not isinstance(source, str) or not source:
            raise ToolkitError("configuration", "Invalid secret reference", 3)
        if not read:
            return None
        try:
            if kind == "env":
                return os.environ[source]
            data = Path(source).expanduser().read_bytes().rstrip(b"\r\n")
            return data if annotation is SecretBytes else data.decode()
        except (KeyError, OSError, UnicodeError, ValueError, RuntimeError):
            raise ToolkitError("configuration", "Cannot read secret reference", 3) from None
    if (
        isinstance(value, dict)
        and isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
    ):
        if getattr(annotation, "__pydantic_root_model__", False):
            return _config_value(annotation.model_fields["root"].annotation, value, read=read)
        return {
            k: _config_value(annotation.model_fields[k].annotation, v, read=read)
            if k in annotation.model_fields
            else v
            for k, v in value.items()
        }
    if origin in (dict, Mapping) and isinstance(value, dict) and len(args) == 2:
        return {k: _config_value(args[1], v, read=read) for k, v in value.items()}
    if origin in (list, Sequence, tuple, set, frozenset) and isinstance(value, list) and args:
        return [
            _config_value(
                args[index]
                if origin is tuple and args[-1] is not Ellipsis and index < len(args)
                else args[0],
                item,
                read=read,
            )
            for index, item in enumerate(value)
        ]
    raise ToolkitError("configuration", "Invalid structure for a secret setting", 3)


def _env_value(annotation: Any, raw: str) -> Any:
    text_types = (str, SecretStr, SecretBytes)
    if annotation in text_types or any(t in text_types for t in get_args(annotation)):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _origin(value: Any) -> str | None:
    """A URL's scheme://host[:port] as httpx connects to it; a default port is left out."""
    try:
        url = httpx.URL(str(value))
    except httpx.InvalidURL:
        return None
    return f"{url.scheme}://{url.netloc.decode('ascii')}" if url.scheme and url.netloc else None


def _check_secret_origin(
    tool: Tool, configured: dict[str, Any], overrides: dict[str, Any], settings: BaseModel
) -> None:
    """A secret from config.yaml goes only to the origin of the endpoint config.yaml gives it.

    An endpoint from a flag or COSMOS_<TOOL>_ENDPOINT on another origin (scheme, host or port)
    is refused, unless the call sets each such secret itself as COSMOS_<TOOL>_<FIELD>.
    """
    prefix = f"COSMOS_{tool.name}_".upper().replace("-", "_")
    field = tool.Settings.model_fields.get("endpoint")
    if field is None or ("endpoint" not in overrides and prefix + "ENDPOINT" not in os.environ):
        return
    secrets = [
        name
        for name, info in tool.Settings.model_fields.items()
        if secret_type(info.annotation)
        and configured.get(name) is not None
        and name not in overrides
        and prefix + name.upper() not in os.environ
    ]
    if not secrets:
        return
    # The file's endpoint is validated as the call's was, so one server has one spelling.
    try:
        bound = TypeAdapter(field.annotation).validate_python(configured.get("endpoint"))
    except ValidationError:
        bound = None
    home = _origin(bound) if bound is not None else None
    target = _origin(settings.endpoint)
    if target is not None and target == home:
        return
    shown = target or "that endpoint"
    where = (
        f"is for {home}, not {shown}"
        if home
        else f"has no endpoint beside it, so it is not sent to {shown}"
    )
    variables = " and ".join(prefix + name.upper() for name in secrets)
    raise ToolkitError(
        "configuration",
        f"The {' and '.join(secrets)} in config.yaml {where}: set {variables} for this call, "
        "empty for none, or bind the endpoint in config.yaml",
        3,
    )


class Runtime:
    def __init__(self, home: Path | None = None, catalog: str | None = None):
        self.home = home or Path(os.environ.get("COSMOS_HOME", "~/.cosmos")).expanduser()
        self.catalog_override = catalog

    @property
    def jobstore(self):
        from .jobs import JobStore

        if not hasattr(self, "_jobstore"):
            self._jobstore = JobStore(self.home / "jobs.sqlite3")
        return self._jobstore

    def snapshot_settings(
        self, tool: Tool, overrides: dict[str, Any], action: str = ""
    ) -> dict[str, Any]:
        """A job's record of a call's settings, with each secret's reference, never its value.

        One read of config.yaml gives the settings and the references. A second read could find
        the action bound to another server, and pair that server's key with this endpoint.
        """
        from .dispatch import public

        configured = self.configured(tool, action) if tool.settings_from_config else {}
        snapshot = public(self.settings(tool, overrides, action, configured=configured))
        # A model endpoint can carry a gateway token. Keep its base URL visible to
        # plugins, and bind the full URL to the same config entry or environment variable.
        endpoint = snapshot.get("endpoint")
        if signed_endpoint(endpoint):
            variable = f"COSMOS_{tool.name}_ENDPOINT".upper().replace("-", "_")
            source = "env" if variable in os.environ else "config"
            original = os.environ.get(variable, configured.get("endpoint"))
            if not isinstance(original, str):
                raise ToolkitError(
                    "invalid_input",
                    f"Set an endpoint with credentials in {variable} or config.yaml",
                    2,
                )
            snapshot["endpoint"] = endpoint.partition("?")[0]
            snapshot["$cosmos_endpoint"] = {
                "source": source,
                "action": action,
                "digest": hashlib.sha256(original.encode()).hexdigest(),
            }
        for name, field in tool.Settings.model_fields.items():
            if secret_type(field.annotation):
                variable = f"COSMOS_{tool.name}_{name}".upper().replace("-", "_")
                marker: dict[str, Any] = {"field": name, "source": "env"}
                if variable not in os.environ:
                    marker = {"field": name, "source": "config"}
                    if name in configured:
                        marker["reference"] = configured[name]
                snapshot[name] = {"$cosmos_secret": marker}
        return snapshot

    def restore_settings(self, tool: Tool, snapshot: dict[str, Any]) -> BaseModel:
        values = dict(snapshot)
        if marker := values.pop("$cosmos_endpoint", None):
            if marker["source"] == "env":
                endpoint = os.environ.get(f"COSMOS_{tool.name}_ENDPOINT".upper().replace("-", "_"))
            else:
                endpoint = self.configured(tool, marker["action"]).get("endpoint")
            if (
                not isinstance(endpoint, str)
                or hashlib.sha256(endpoint.encode()).hexdigest() != marker["digest"]
            ):
                raise ToolkitError(
                    "configuration",
                    "The submitted endpoint has changed or is unavailable. Restore the original "
                    "setting or submit a new job with a fresh --idempotency-key.",
                    3,
                )
            values["endpoint"] = endpoint
        # Resolve secret fields only from the source selected at submission.
        for name, field in tool.Settings.model_fields.items():
            if not secret_type(field.annotation):
                continue
            variable = f"COSMOS_{tool.name}_{name}".upper().replace("-", "_")
            # Jobs created before this setting was declared have no saved source.
            marker = values[name]["$cosmos_secret"] if name in values else {}
            source = marker.get("source") or ("env" if variable in os.environ else "config")
            if source == "env":
                if variable not in os.environ:
                    raise ToolkitError("configuration", f"Missing secret reference {variable}", 3)
                values[name] = _env_value(field.annotation, os.environ[variable])
            elif "reference" in marker:
                # What the file set when the job was submitted, null included.
                values[name] = _config_value(field.annotation, marker["reference"], read=True)
            else:
                # The file set none, or the job is from before the setting was declared. The file
                # is not read now: the action may be bound to another server since.
                values.pop(name, None)
        try:
            return tool.Settings.model_validate(values, by_name=True, by_alias=False)
        except ValidationError as exc:
            raise ToolkitError(
                "configuration", "Cannot resolve submitted settings snapshot", 3
            ) from exc

    @property
    def config_path(self) -> Path:
        return self.home / "config.yaml"

    def config(self) -> Config:
        # config.json is the earlier format: read while there is no config.yaml, then left as is.
        legacy = self.home / "config.json"
        path = legacy if legacy.exists() and not self.config_path.exists() else self.config_path
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text) if path == legacy else yaml.safe_load(text)
            return Config.model_validate({} if data is None else data)
        except FileNotFoundError:
            return Config()
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ToolkitError("configuration", f"Cannot read {path}", 3) from exc

    def save(self, config: Config) -> None:
        text = yaml.safe_dump(
            config.model_dump(mode="json", exclude_defaults=True), sort_keys=False
        )
        try:
            atomic_write(self.config_path, text)
        except OSError as exc:
            raise ToolkitError("configuration", f"Cannot write {self.config_path}", 3) from exc

    def action_settings(
        self, tool: Tool, config: Config | None = None
    ) -> dict[str, dict[str, Any]]:
        """settings.<tool>.actions: the actions the file gives settings of their own."""
        if "actions" in tool.Settings.model_fields:  # the tool's own setting
            return {}
        if config is None:
            config = self.config()
        actions = config.settings.get(tool.name, {}).get("actions") or {}
        if not actions:
            return {}
        # A tool without actions runs one command, named "": it takes no action settings.
        if not isinstance(actions, dict) or set(actions) - (set(tool.commands()) - {""}):
            raise ToolkitError("configuration", f"Unknown actions in settings.{tool.name}", 3)
        # An action written with nothing under it, or {}, has no settings of its own.
        actions = {name: own for name, own in actions.items() if own not in (None, {})}
        if not all(isinstance(own, dict) for own in actions.values()):
            raise ToolkitError("configuration", f"Invalid settings.{tool.name}.actions", 3)
        return actions

    def configured(self, tool: Tool, action: str = "") -> dict[str, Any]:
        """The file's settings.<tool>, with settings.<tool>.actions.<action> over them.

        Both come from one read of the file.
        """
        config = self.config()
        block = dict(config.settings.get(tool.name, {}))
        if "actions" not in tool.Settings.model_fields:
            block.pop("actions", None)
        return block | self.action_settings(tool, config).get(action, {})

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

    def settings(
        self,
        tool: Tool,
        overrides: dict[str, Any],
        action: str = "",
        *,
        configured: dict[str, Any] | None = None,
    ) -> BaseModel:
        """Overrides over the environment over configured, the file's block (read when None)."""
        if configured is None:
            configured = self.configured(tool, action) if tool.settings_from_config else {}
        values = dict(configured)
        for field in tool.Settings.model_fields:
            variable = f"COSMOS_{tool.name}_{field}".upper().replace("-", "_")
            annotation = tool.Settings.model_fields[field].annotation
            if field in values:
                values[field] = _config_value(
                    annotation,
                    values[field],
                    read=variable not in os.environ and field not in overrides,
                )
            if variable in os.environ:
                values[field] = _env_value(annotation, os.environ[variable])
        values.update(overrides)
        if set(values) - tool.Settings.model_fields.keys():
            raise ToolkitError("configuration", f"Unknown settings for {tool.name!r}", 3)
        try:
            settings = tool.Settings.model_validate(values, by_name=True, by_alias=False)
        except ValidationError as exc:
            # ValidationError strings may contain raw credentials.
            fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
            raise ToolkitError("configuration", f"Invalid settings fields: {fields}", 3) from exc
        # Both readiness and submission resolve settings here, before any request.
        if "endpoint" in overrides:
            endpoint = str(getattr(settings, "endpoint", ""))
            if signed_endpoint(endpoint) or redact_credentials(endpoint) != endpoint:
                variable = f"COSMOS_{tool.name}_ENDPOINT".upper().replace("-", "_")
                raise ToolkitError(
                    "invalid_input",
                    f"Remove credentials from --endpoint. Use config.yaml or use {variable} "
                    "for a signed gateway URL.",
                    2,
                )
        # Checked on the validated endpoint, the URL the call connects to.
        _check_secret_origin(tool, configured, overrides, settings)
        return settings
