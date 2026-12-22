# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Explicit package mutations; remote packages are verified and pinned before installation."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as metadata
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

from .catalog import CatalogEntry, CatalogView
from .contracts import ToolkitError
from .discovery import read_manifest


def run(arguments: list[str], *, cwd: Path | None = None, timeout: int = 300) -> str:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    # Every command keeps Git LFS files as pointers: a checkout by URL has no remote for git-lfs.
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", GIT_LFS_SKIP_SMUDGE="1")
    try:
        result = subprocess.run(
            arguments,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolkitError(
            "installer", "Cannot run installer or Git (missing executable or timeout)", 4
        ) from exc
    if result.returncode:
        # Installer output can contain credentials from ambient configuration; do not echo it.
        raise ToolkitError("installer", f"{Path(arguments[0]).name} exited {result.returncode}", 1)
    return result.stdout.strip()


def _installed(distribution: str) -> bool:
    try:
        metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return False
    return True


def package_command(verb: str, spec: str, *, refresh: str | None = None) -> None:
    """Run ``uv pip`` or ``pip`` ``verb`` on ``spec`` for the interpreter running the CLI.

    ``refresh`` names the distribution that ``spec`` provides. pip keeps an installed
    distribution whose version equals the new one, even when ``spec`` names another commit,
    so an update that did not bump the version would keep the old code. pip then reinstalls
    that one distribution without touching its dependencies. uv reinstalls on its own when
    the source changes.
    """
    if uv := shutil.which("uv"):
        run([uv, "pip", verb, "--python", sys.executable, "--", spec])
    elif importlib.util.find_spec("pip"):
        command = [sys.executable, "-m", "pip", "--disable-pip-version-check", verb]
        command += ["--yes"] if verb == "uninstall" else ["--no-input"]
        stale = refresh is not None and _installed(refresh)
        run([*command, "--", spec])
        if stale:
            run([*command, "--force-reinstall", "--no-deps", "--", spec])
    else:
        raise ToolkitError("configuration", "Install uv or pip in the CLI environment first", 3)
    importlib.invalidate_caches()


def verify(root: Path, entry: CatalogEntry) -> Path:
    root = root.resolve()
    package = (root / entry.path).resolve()
    manifest_path = (root / entry.manifest).resolve()
    if not package.is_relative_to(root) or not manifest_path.is_relative_to(package):
        raise ToolkitError("catalog", "Plugin paths escape the package directory", 3)
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        raise ToolkitError("catalog", "Catalog manifest is missing from its repository", 3) from exc
    if hashlib.sha256(raw).hexdigest() != entry.manifest_sha256:
        raise ToolkitError(
            "catalog_changed", "Manifest changed; regenerate or refresh the catalog", 3
        )
    actual = read_manifest(manifest_path)
    if actual.model_dump() != entry.model_dump(include=set(type(actual).model_fields)):
        raise ToolkitError("catalog_changed", "Catalog metadata differs from the manifest", 3)
    if not (package / "pyproject.toml").is_file():
        raise ToolkitError("catalog", "Catalog package has no pyproject.toml", 3)
    return package


def install(view: CatalogView, entry: CatalogEntry) -> str | None:
    if not entry.is_compatible:
        raise ToolkitError("incompatible", f"Plugin requires toolkit {entry.requires_toolkit}", 3)
    if view.root is not None:
        package_command("install", str(verify(view.root, entry)), refresh=entry.distribution)
        return None
    git = shutil.which("git")
    if not git:
        raise ToolkitError("configuration", "Git is required to install a remote catalog plugin", 3)
    with tempfile.TemporaryDirectory(prefix="cosmos-plugin-") as folder:
        root = Path(folder)
        command = [git, "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never"]
        run([*command, "init", "--quiet", str(root)], timeout=120)
        run(
            [
                *command,
                "fetch",
                "--quiet",
                "--depth=1",
                "--",
                view.catalog.repository,
                view.catalog.revision,
            ],
            cwd=root,
            timeout=120,
        )
        commit = run([*command, "rev-parse", "FETCH_HEAD"], cwd=root, timeout=120)
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ToolkitError("catalog", "Git returned an invalid commit", 3)
        run([*command, "checkout", "--quiet", "--detach", commit], cwd=root, timeout=120)
        verify(root, entry)
    spec = f"git+{view.catalog.repository}@{commit}#subdirectory={quote(entry.path, safe='/')}"
    package_command("install", spec, refresh=entry.distribution)
    return commit
