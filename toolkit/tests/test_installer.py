# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import asyncio
import importlib.metadata as metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_toolkit import ToolkitError, discovery, installer
from cosmos_toolkit.builtins import builtin_tools
from cosmos_toolkit.catalog import Catalog, CatalogEntry, CatalogView
from cosmos_toolkit.contracts import Context, Empty
from cosmos_toolkit.management import Install, Named, install, remove, update


def entry():
    return CatalogEntry(
        name="sample",
        summary="Sample",
        distribution="sample-echo",
        tools={"echo": "unit_echo:Echo"},
        path="plugins/sample",
        manifest="plugins/sample/cosmos-plugin.toml",
        manifest_sha256="a" * 64,
    )


@pytest.mark.parametrize("name", builtin_tools())
def test_catalog_install_rejects_builtin_name_before_install(runtime, monkeypatch, name):
    from cosmos_toolkit import management

    item = entry()
    item.tools = {name: "unit_echo:Echo"}
    view = CatalogView(Catalog(repository="https://example.com/repo.git", plugins=[item]), "local")
    monkeypatch.setattr(management.catalog, "read", lambda runtime: view)
    monkeypatch.setattr(installer, "install", lambda *args: pytest.fail("Must not install"))
    with pytest.raises(ToolkitError, match=f"{name!r} is reserved") as error:
        asyncio.run(install(Context(runtime), Install(name="sample"), Empty()))
    assert (error.value.code, error.value.exit_code) == ("conflict", 3)
    assert not runtime.config_path.exists()


def test_remote_install_pins_verified_commit(monkeypatch):
    item = entry()
    view = CatalogView(
        Catalog(repository="https://example.com/repo.git", revision="main", plugins=[item]),
        "https://example.com/catalog.json",
    )
    sha = "b" * 40
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        return sha if "rev-parse" in args else ""

    checked = []
    installed = []
    monkeypatch.setattr(installer.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(installer, "run", run)
    monkeypatch.setattr(installer, "verify", lambda root, item: checked.append(item))
    monkeypatch.setattr(
        installer,
        "package_command",
        lambda verb, spec, **kwargs: installed.append((verb, spec, kwargs)),
    )
    assert installer.install(view, item) == sha
    assert checked == [item]
    assert installed == [
        (
            "install",
            f"git+https://example.com/repo.git@{sha}#subdirectory=plugins/sample",
            {"refresh": "sample-echo"},
        )
    ]
    assert any("--depth=1" in args for args in commands)


def _pip_only(monkeypatch, installed: set[str]):
    """Run Git and pip, but no uv, with ``installed`` distributions present; record commands."""
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        return "c" * 40 if "rev-parse" in args else ""

    monkeypatch.setattr(
        installer.shutil, "which", lambda name: "/bin/git" if name == "git" else None
    )
    monkeypatch.setattr(installer.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(metadata, "distribution", lambda name: _distribution(name, installed))
    monkeypatch.setattr(installer, "run", run)
    return commands


def _distribution(name: str, installed: set[str]) -> SimpleNamespace:
    if name not in installed:
        raise metadata.PackageNotFoundError(name)
    return SimpleNamespace(name=name, version="0.1")


def test_pip_update_replaces_the_code_of_an_unchanged_version(monkeypatch):
    # pip treats an installed distribution of the same version as satisfied, even when
    # the spec names another commit, so a plain install would keep the old code.
    commands = _pip_only(monkeypatch, {"sample-echo"})
    monkeypatch.setattr(installer, "verify", lambda root, item: root / item.path)
    item = entry()
    view = CatalogView(Catalog(repository="https://example.com/repo.git", plugins=[item]), "remote")
    sha = installer.install(view, item)
    spec = f"git+https://example.com/repo.git@{sha}#subdirectory=plugins/sample"
    pip = [installer.sys.executable, "-m", "pip", "--disable-pip-version-check", "install"]
    assert [args for args in commands if args[0] == installer.sys.executable] == [
        [*pip, "--no-input", "--", spec],
        [*pip, "--no-input", "--force-reinstall", "--no-deps", "--", spec],
    ]


def test_pip_installs_a_new_plugin_once(monkeypatch):
    commands = _pip_only(monkeypatch, set())
    installer.package_command("install", "/catalog/plugins/sample", refresh="sample-echo")
    assert len(commands) == 1 and "--force-reinstall" not in commands[0]


def test_pip_uninstall_runs_once(monkeypatch):
    commands = _pip_only(monkeypatch, {"sample-echo"})
    installer.package_command("uninstall", "sample-echo")
    assert len(commands) == 1 and commands[0][-3:] == ["--yes", "--", "sample-echo"]


def test_uv_installs_with_one_command(monkeypatch):
    # uv compares the requested source with the installed one and reinstalls by itself.
    commands = []
    monkeypatch.setattr(installer.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(installer, "run", lambda args, **kwargs: commands.append(args) or "")
    installer.package_command("install", "/catalog/plugins/sample", refresh="sample-echo")
    assert commands == [
        [
            "/bin/uv",
            "pip",
            "install",
            "--python",
            installer.sys.executable,
            "--",
            "/catalog/plugins/sample",
        ]
    ]


def test_local_catalog_install_refreshes_the_plugin_distribution(tmp_path, monkeypatch):
    item = entry()
    view = CatalogView(
        Catalog(repository="https://example.com/repo.git", plugins=[item]), "local", tmp_path
    )
    installed = []
    monkeypatch.setattr(installer, "verify", lambda root, item: root / item.path)
    monkeypatch.setattr(
        installer,
        "package_command",
        lambda verb, spec, **kwargs: installed.append((verb, spec, kwargs)),
    )
    assert installer.install(view, item) is None
    assert installed == [("install", str(tmp_path / "plugins/sample"), {"refresh": "sample-echo"})]


def test_installed_reads_distribution_metadata():
    assert installer._installed("pytest")
    assert not installer._installed("cosmos-toolkit-no-such-distribution")


def test_failed_verification_runs_no_installer(monkeypatch):
    item = entry()
    view = CatalogView(
        Catalog(repository="https://example.com/repo.git", plugins=[item]), "local", Path("/tmp")
    )

    def refused(*args):
        raise ToolkitError("catalog_changed", "Manifest changed", 3)

    monkeypatch.setattr(installer, "verify", refused)
    monkeypatch.setattr(installer, "package_command", lambda *args: pytest.fail("Must not install"))
    with pytest.raises(ToolkitError):
        installer.install(view, item)


def test_incompatible_entry_runs_no_installer(monkeypatch):
    item = entry()
    item.requires_toolkit = ">=99"
    view = CatalogView(Catalog(repository="https://example.com/repo.git", plugins=[item]), "local")
    monkeypatch.setattr(installer, "run", lambda *args, **kwargs: pytest.fail("Must not run"))
    with pytest.raises(ToolkitError, match="requires toolkit"):
        installer.install(view, item)


def test_failed_install_validation_keeps_plugin_disabled(runtime, monkeypatch):
    from cosmos_toolkit import management

    item = entry()
    view = CatalogView(
        Catalog(repository="https://example.com/repo.git", plugins=[item]), "catalog"
    )
    monkeypatch.setattr(management.catalog, "read", lambda runtime: view)
    monkeypatch.setattr(installer, "install", lambda *args: "b" * 40)
    with pytest.raises(ToolkitError, match="No installed plugin"):
        asyncio.run(install(Context(runtime), Install(name="sample"), Empty()))
    state = runtime.config().plugins["sample"]
    assert state.disabled is True and state.commit == "b" * 40


def test_no_enable_skips_import_validation(runtime, monkeypatch):
    from cosmos_toolkit import management

    item = entry()
    view = CatalogView(
        Catalog(repository="https://example.com/repo.git", plugins=[item]), "catalog"
    )
    monkeypatch.setattr(management.catalog, "read", lambda runtime: view)
    monkeypatch.setattr(installer, "install", lambda *args: "b" * 40)
    asyncio.run(install(Context(runtime), Install(name="sample", enable=False), Empty()))
    assert runtime.config().plugins["sample"].disabled


def test_failed_uninstall_keeps_disabled_state(runtime, monkeypatch):
    plugin = discovery.Plugin("sample", "sample-echo")
    monkeypatch.setattr(discovery, "discover", lambda: discovery.Snapshot([plugin]))

    def failed(*args):
        raise ToolkitError("installer", "Failed")

    monkeypatch.setattr(installer, "package_command", failed)
    with pytest.raises(ToolkitError):
        asyncio.run(remove(Context(runtime), Named(name="sample"), Empty()))
    assert runtime.config().plugins["sample"].disabled


def test_shared_distribution_is_not_uninstalled(runtime, monkeypatch):
    snapshot = discovery.Snapshot(
        [discovery.Plugin("sample", "shared"), discovery.Plugin("other", "shared")]
    )
    monkeypatch.setattr(discovery, "discover", lambda: snapshot)
    monkeypatch.setattr(
        installer, "package_command", lambda *args: pytest.fail("Must not uninstall")
    )
    with pytest.raises(ToolkitError, match="other plugins"):
        asyncio.run(remove(Context(runtime), Named(name="sample"), Empty()))


def test_update_requires_provenance(runtime):
    with pytest.raises(ToolkitError, match="catalog-installed"):
        asyncio.run(update(Context(runtime), Named(name="unknown"), Empty()))


def test_direct_entry_points_support_multiple_tools_in_one_package(monkeypatch):
    dist = SimpleNamespace(name="sample-kit", version="1.0")
    entries = [
        metadata.EntryPoint(name=n, value=f"unit_echo:{n}", group="cosmos.tools")._for(dist)
        for n in ("first", "second")
    ]
    monkeypatch.setattr(
        discovery.metadata,
        "entry_points",
        lambda *, group: entries if group == "cosmos.tools" else [],
    )
    snapshot = discovery.discover()
    assert len(snapshot.plugins) == 1
    assert set(snapshot.plugins[0].tools) == {"first", "second"}


def test_installer_never_uses_shell_and_scrubs_git_overrides(monkeypatch):
    seen = {}
    monkeypatch.setenv("GIT_DIR", "/unrelated/repo")
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", "/unrelated/objects")
    monkeypatch.setenv("GIT_LFS_SKIP_SMUDGE", "0")

    def subprocess_run(args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="ok")

    monkeypatch.setattr(installer.subprocess, "run", subprocess_run)
    assert installer.run(["git", "--version"]) == "ok"
    assert "GIT_DIR" not in seen["env"]
    assert "GIT_OBJECT_DIRECTORY" not in seen["env"]
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert seen["env"]["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert seen.get("shell", False) is False


def test_remote_checkout_uses_real_git_before_install(tmp_path, monkeypatch):
    """Exercise actual fetch/checkout/verification with a local transport substituted for HTTPS."""
    import hashlib
    import subprocess

    from cosmos_toolkit.discovery import MANIFEST, Manifest

    repo = tmp_path / "repo"
    package = repo / "plugins" / "sample"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text('[project]\nname="sample-echo"\nversion="0.1"\n')
    manifest = package / MANIFEST
    manifest.write_text(
        'name="sample"\nsummary="Sample"\ndistribution="sample-echo"\n'
        '[tools]\necho="unit_echo:Echo"\n'
    )

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-b", "main")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "fixture")
    sha = git("rev-parse", "HEAD")
    item = CatalogEntry(
        **Manifest.model_validate(
            {
                "name": "sample",
                "summary": "Sample",
                "distribution": "sample-echo",
                "tools": {"echo": "unit_echo:Echo"},
            }
        ).model_dump(),
        path="plugins/sample",
        manifest="plugins/sample/cosmos-plugin.toml",
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    view = CatalogView(Catalog(repository="https://example.com/repo.git", plugins=[item]), "remote")
    actual_run = installer.run

    def local_transport(args, **kwargs):
        args = [str(repo) if arg == view.catalog.repository else arg for arg in args]
        args = [
            "protocol.file.allow=always" if arg == "protocol.file.allow=never" else arg
            for arg in args
        ]
        return actual_run(args, **kwargs)

    installed = []
    monkeypatch.setattr(installer, "run", local_transport)
    monkeypatch.setattr(
        installer, "package_command", lambda verb, spec, **kwargs: installed.append(spec)
    )
    assert installer.install(view, item) == sha
    assert f"@{sha}#subdirectory=plugins/sample" in installed[0]
