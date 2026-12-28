# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""An in-repository catalog, readable locally or over HTTPS without importing plugins."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from .contracts import ToolkitError
from .discovery import MANIFEST, Manifest, read_manifest
from .http_client import sync_client
from .runtime import Runtime, atomic_write

DEFAULT_URL = "https://raw.githubusercontent.com/NVIDIA/cosmos/main/toolkit/catalog.json"
MAX_INDEX_BYTES = 2 * 1024 * 1024
SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def https_url(value: str) -> str:
    parts = urlsplit(value)
    if (
        not value.isprintable()
        or any(c.isspace() for c in value)
        or parts.scheme != "https"
        or not parts.hostname
        or parts.username
        or parts.password
    ):
        raise ValueError("An HTTPS URL without embedded credentials is required")
    return value


def relative_path(value: str) -> str:
    parts = value.split("/")
    if (
        not value.isprintable()
        or "\\" in value
        or not value
        or any(p in {"", ".", ".."} for p in parts)
    ):
        raise ValueError("Expected a repository-relative path")
    return value


class CatalogEntry(Manifest):
    path: str
    manifest: str
    manifest_sha256: SHA256

    @field_validator("path", "manifest")
    @classmethod
    def safe_path(cls, value: str) -> str:
        return relative_path(value)


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=1, ge=1, le=1)
    repository: str
    revision: str = "main"
    plugins: list[CatalogEntry]

    @field_validator("repository")
    @classmethod
    def repository_url(cls, value: str) -> str:
        return https_url(value)

    @field_validator("revision")
    @classmethod
    def safe_revision(cls, value: str) -> str:
        if (
            not value
            or value.startswith("-")
            or not value.isprintable()
            or any(c.isspace() for c in value)
        ):
            raise ValueError("Expected a Git revision")
        return value

    @field_validator("plugins")
    @classmethod
    def unique_names(cls, entries: list[CatalogEntry]) -> list[CatalogEntry]:
        if len({entry.name for entry in entries}) != len(entries):
            raise ValueError("Catalog contains duplicate plugin names")
        return entries


@dataclass(frozen=True)
class CatalogView:
    catalog: Catalog
    source: str
    root: Path | None = None
    cached_at: str | None = None

    def find(self, name: str) -> CatalogEntry:
        for entry in self.catalog.plugins:
            if entry.name == name:
                return entry
        raise ToolkitError("not_found", f"No catalog plugin named {name!r}", 5)


def parse(raw: bytes) -> Catalog:
    if len(raw) > MAX_INDEX_BYTES:
        raise ToolkitError("catalog", "Catalog exceeds the 2 MiB limit", 3)
    try:
        return Catalog.model_validate_json(raw)
    except (ValueError, RecursionError) as exc:
        raise ToolkitError("catalog", "Invalid catalog document", 3) from exc


def default_source() -> str:
    checkout = Path(__file__).resolve().parents[2] / "catalog.json"
    if checkout.is_file():
        return str(checkout)
    return DEFAULT_URL


def fetch(url: str) -> bytes:
    """Validate each redirect before following it, including its transport scheme."""
    with sync_client(timeout=30, follow_redirects=False) as client:
        for _ in range(6):
            https_url(url)
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    if "location" not in response.headers:
                        raise ToolkitError("catalog", "Catalog redirect has no destination", 3)
                    url = urljoin(url, response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise ToolkitError(
                        "catalog", f"Catalog returned HTTP {response.status_code}", 3
                    )
                chunks: list[bytes] = []
                size = 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > MAX_INDEX_BYTES:
                        raise ToolkitError("catalog", "Catalog exceeds the 2 MiB limit", 3)
                    chunks.append(chunk)
                return b"".join(chunks)
    raise ToolkitError("catalog", "Too many catalog redirects", 3)


def selected(runtime: Runtime) -> str:
    """The catalog source in effect: --catalog, COSMOS_CATALOG, configuration, then the default."""
    return (
        runtime.catalog_override
        or os.environ.get("COSMOS_CATALOG")
        or runtime.config().catalog
        or default_source()
    )


def read(runtime: Runtime) -> CatalogView:
    source = selected(runtime)
    if not urlsplit(source).scheme:
        path = Path(source).expanduser().resolve()
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_INDEX_BYTES + 1)
        except OSError as exc:
            raise ToolkitError("catalog", "Cannot read the local catalog", 3) from exc
        root = next((p for p in path.parents if (p / ".git").exists()), None)
        return CatalogView(parse(raw), str(path), root)
    try:
        https_url(source)
    except ValueError as exc:
        raise ToolkitError(
            "configuration", "Catalog source must be a path or an HTTPS URL", 3
        ) from exc
    digest = hashlib.sha256(source.encode()).hexdigest()
    cache = runtime.home / "cache" / f"catalog-{digest}.json"
    try:
        raw = fetch(source)
    except httpx.TransportError:
        try:
            with cache.open("rb") as stream:
                catalog = parse(stream.read(MAX_INDEX_BYTES + 1))
            date = datetime.fromtimestamp(cache.stat().st_mtime, UTC).isoformat()
            return CatalogView(catalog, source, cached_at=date)
        except (OSError, ToolkitError) as cached_error:
            raise ToolkitError(
                "unreachable", "Catalog is unreachable and has no usable cache", 4
            ) from cached_error
    except (httpx.HTTPError, ValueError) as exc:
        raise ToolkitError("catalog", "Cannot fetch the HTTPS catalog", 3) from exc
    catalog = parse(raw)
    try:
        atomic_write(cache, raw.decode("utf-8"))
    except OSError:
        pass  # A read-only cache does not prevent browsing a successfully downloaded catalog.
    return CatalogView(catalog, source)


def build(root: Path, repository: str, revision: str = "main") -> Catalog:
    """Build a deterministic catalog from plugin manifests in a monorepo."""
    root = root.resolve()
    entries: list[CatalogEntry] = []
    for manifest_path in sorted(root.rglob(MANIFEST)):
        relative = manifest_path.relative_to(root)
        if any(p.startswith(".") or p in {"dist", "build", "node_modules"} for p in relative.parts):
            continue
        if manifest_path.is_symlink() or not manifest_path.resolve().is_relative_to(root):
            raise ToolkitError("catalog", "A catalog manifest must be a regular repository file", 3)
        manifest = read_manifest(manifest_path)
        if not manifest.listed:
            continue
        # A src-layout package stores its manifest below the package's pyproject.toml.
        package = next((p for p in manifest_path.parents if (p / "pyproject.toml").is_file()), None)
        if package is None or package == root or not package.is_relative_to(root):
            raise ToolkitError("catalog", f"No package pyproject.toml for {relative}", 3)
        entries.append(
            CatalogEntry(
                **manifest.model_dump(),
                path=package.relative_to(root).as_posix(),
                manifest=relative.as_posix(),
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            )
        )
    try:
        return Catalog(repository=repository, revision=revision, plugins=entries)
    except ValidationError as exc:
        raise ToolkitError("catalog", "Invalid or duplicate catalog entries", 3) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the monorepo Cosmos plugin catalog")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root, args.repository, args.revision)
    atomic_write(args.output, result.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
