# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from cosmos_toolkit import ToolkitError, catalog, installer
from cosmos_toolkit.discovery import MANIFEST

HTTP_CLIENT = httpx.Client


@pytest.fixture
def index(tmp_path, disk):
    (tmp_path / ".git").mkdir()
    (disk / "pyproject.toml").write_text('[project]\nname="sample-echo"\nversion="0.1"\n')
    data = catalog.build(tmp_path, "https://github.com/example/monorepo.git")
    file = tmp_path / "catalog.json"
    file.write_text(data.model_dump_json())
    return file, data


def test_builder_and_local_reader_require_no_plugin_import(index, disk, runtime, monkeypatch):
    file, expected = index
    (disk / "__init__.py").write_text('raise RuntimeError("do not import")')
    runtime.catalog_override = str(file)
    view = catalog.read(runtime)
    assert view.catalog == expected
    assert view.root == file.parent
    assert view.find("sample").tools == {"echo": "unit_echo:Echo"}
    assert (
        view.find("sample").manifest_sha256
        == hashlib.sha256((disk / MANIFEST).read_bytes()).hexdigest()
    )
    assert installer.verify(view.root, view.find("sample")) == disk


def test_generated_catalog_matches_committed_file():
    root = Path(__file__).resolve().parents[2]
    expected = catalog.build(root, "https://github.com/NVIDIA/cosmos.git")
    assert expected == catalog.parse((root / "toolkit/catalog.json").read_bytes())


def test_packaged_guidance_stays_out_of_the_catalog(index, disk):
    file, data = index
    with (disk / MANIFEST).open("a", encoding="utf-8") as manifest:
        manifest.write("""
[guidance.echo.resources.example]
summary = "Packaged guidance"
content = "Example"
""")
    [entry] = catalog.build(file.parent, data.repository).plugins
    assert "guidance" not in entry.model_dump()
    assert installer.verify(file.parent, entry) == disk


def test_unlisted_plugins_are_omitted(index, disk):
    file, _ = index
    manifest = disk / MANIFEST
    manifest.write_text(manifest.read_text().replace("[tools]", "listed = false\n[tools]"))
    assert catalog.build(file.parent, "https://example.com/repo.git").plugins == []


def test_changed_or_forged_manifest_cannot_be_installed(index, runtime, disk):
    file, data = index
    runtime.catalog_override = str(file)
    view = catalog.read(runtime)
    entry = data.plugins[0]
    (disk / MANIFEST).write_text((disk / MANIFEST).read_text().replace("Sample", "Changed"))
    with pytest.raises(ToolkitError, match="Manifest changed"):
        installer.verify(view.root, entry)
    entry.manifest_sha256 = hashlib.sha256((disk / MANIFEST).read_bytes()).hexdigest()
    with pytest.raises(ToolkitError, match="metadata differs"):
        installer.verify(view.root, entry)


def test_catalog_paths_cannot_escape_repository(index):
    _, data = index
    for path in ("../outside", "/tmp/package", "a/../../b", "a\\b", "a/./b", "a//b"):
        value = data.model_dump()
        value["plugins"][0]["path"] = path
        with pytest.raises(ValidationError):
            catalog.Catalog.model_validate(value)


def client_mock(monkeypatch, handler):
    real_client = HTTP_CLIENT
    monkeypatch.setattr(
        catalog.httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_https_cache_is_used_only_on_transport_failure(index, runtime, monkeypatch):
    _, data = index
    runtime.catalog_override = "https://example.com/catalog.json"
    client_mock(monkeypatch, lambda request: httpx.Response(200, text=data.model_dump_json()))
    first = catalog.read(runtime)
    assert first.cached_at is None
    assert first.root is None

    def offline(request):
        raise httpx.ConnectError("offline")

    client_mock(monkeypatch, offline)
    cached = catalog.read(runtime)
    assert cached.catalog == first.catalog
    assert cached.cached_at is not None
    assert len(list((runtime.home / "cache").glob("*.json"))) == 1
    client_mock(monkeypatch, lambda request: httpx.Response(403))
    with pytest.raises(ToolkitError, match="HTTP 403"):
        catalog.read(runtime)


def test_cache_is_specific_to_catalog_url(index, runtime, monkeypatch):
    _, data = index
    runtime.catalog_override = "https://example.com/first.json"
    client_mock(monkeypatch, lambda request: httpx.Response(200, text=data.model_dump_json()))
    catalog.read(runtime)
    runtime.catalog_override = "https://example.com/second.json"

    def offline(request):
        raise httpx.ConnectError("offline")

    client_mock(monkeypatch, offline)
    with pytest.raises(ToolkitError, match="no usable cache"):
        catalog.read(runtime)


def test_redirects_are_validated_before_request(monkeypatch):
    seen = []

    def redirect(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://unsafe.example/index.json"})

    client_mock(monkeypatch, redirect)
    with pytest.raises(ValueError, match="HTTPS"):
        catalog.fetch("https://example.com/index.json")
    assert seen == ["https://example.com/index.json"]


def test_https_release_redirect_is_followed(index, monkeypatch):
    _, data = index
    seen = []

    def response(request):
        seen.append(str(request.url))
        if len(seen) == 1:
            return httpx.Response(302, headers={"Location": "https://assets.example/index.json"})
        return httpx.Response(200, text=data.model_dump_json())

    client_mock(monkeypatch, response)
    assert catalog.parse(catalog.fetch("https://example.com/index.json")) == data
    assert len(seen) == 2


@pytest.mark.parametrize(
    "source",
    [
        "http://example.com/catalog.json",
        "https://user:secret@example.com/catalog.json",
        "file:///etc/passwd",
        "https://example.com/a\n.json",
    ],
)
def test_invalid_remote_source_is_configuration_error(runtime, source):
    runtime.catalog_override = source
    with pytest.raises(ToolkitError) as failure:
        catalog.read(runtime)
    assert failure.value.code == "configuration"
    assert "secret" not in str(failure.value)


def test_duplicate_names_and_invalid_versions_are_rejected(index):
    _, data = index
    value = data.model_dump()
    value["plugins"] *= 2
    with pytest.raises(ValidationError, match="duplicate"):
        catalog.Catalog.model_validate(value)
    value["plugins"] = value["plugins"][:1]
    value["plugins"][0]["requires_toolkit"] = ">>>broken"
    with pytest.raises(ValidationError):
        catalog.Catalog.model_validate(value)


def test_oversized_catalog_is_rejected(index, monkeypatch):
    client_mock(
        monkeypatch,
        lambda request: httpx.Response(200, content=b"x" * (catalog.MAX_INDEX_BYTES + 1)),
    )
    with pytest.raises(ToolkitError, match="2 MiB"):
        catalog.fetch("https://example.com/catalog.json")


def test_search_and_info_work_without_installation(index, invoke, monkeypatch):
    file, _ = index
    monkeypatch.delenv("COSMOS_PLUGIN_PATH")
    result = invoke("--catalog", str(file), "plugin", "search", "--query", "ECHO")
    assert result.exit_code == 0, result.output
    found = json.loads(result.stdout)["result"]["plugins"]
    assert found[0]["installed"] is False
    assert found[0]["compatible"] is True
    result = invoke("--catalog", str(file), "plugin", "info", "--name", "sample")
    assert result.exit_code == 0
    assert json.loads(result.stdout)["result"]["tools"] == {"echo": "unit_echo:Echo"}


def test_plugin_check_reports_the_catalog_it_loads(index, invoke):
    file, _ = index
    for command in (["plugin", "--check"], ["plugin", "search", "--check"]):
        result = invoke("--catalog", str(file), *command)
        assert result.exit_code == 0, result.output
        report = json.loads(result.stdout)["result"]
        assert report["ready"] is True
        assert report["catalog"] == str(file.resolve())
        assert report["cached_at"] is None
        assert report["plugins"] == ["sample"]


def test_plugin_check_is_not_ready_when_the_catalog_cannot_load(tmp_path, invoke, monkeypatch):
    client_mock(monkeypatch, lambda request: httpx.Response(404))
    for source, message in (
        ("https://example.com/catalog.json", "Catalog returned HTTP 404"),
        (str(tmp_path / "missing.json"), "Cannot read the local catalog"),
    ):
        # Every action's check makes the tool's check, even one that reads no catalog.
        for command in (["plugin", "--check"], ["plugin", "list", "--check"]):
            result = invoke("--catalog", source, *command)
            assert result.exit_code == 3, result.output
            report = json.loads(result.stdout)["result"]
            assert report["ready"] is False
            assert report["catalog"] == source
            assert [blocker["message"] for blocker in report["blockers"]] == [message]


def test_plugin_check_names_no_source_it_refused(invoke, runtime):
    result = invoke(
        "--catalog", "https://user:secret@example.com/catalog.json", "plugin", "--check"
    )
    assert result.exit_code == 3, result.output
    assert "secret" not in result.output
    report = json.loads(result.stdout)["result"]
    assert "catalog" not in report
    assert report["blockers"][0]["code"] == "configuration"
    # An unreadable config.yaml gets the catalog's next action, not one for plugin settings.
    runtime.home.mkdir(parents=True, exist_ok=True)
    runtime.config_path.write_text("[", encoding="utf-8")
    result = invoke("plugin", "--check")
    assert result.exit_code == 3, result.output
    report = json.loads(result.stdout)["result"]
    assert "catalog" not in report
    [blocker] = report["blockers"]
    assert blocker["message"] == f"Cannot read {runtime.config_path}"
    assert "--catalog, COSMOS_CATALOG" in blocker["next_action"]


def test_plugin_check_names_the_published_default_when_it_is_missing(invoke, monkeypatch):
    # An installed wheel before the catalog is published on main.
    published = "https://raw.githubusercontent.com/NVIDIA/cosmos/main/toolkit/catalog.json"
    monkeypatch.setattr(catalog, "default_source", lambda: catalog.DEFAULT_URL)
    requested: list[str] = []

    def missing(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(404)

    client_mock(monkeypatch, missing)
    result = invoke("plugin", "--check")
    assert result.exit_code == 3, result.output
    report = json.loads(result.stdout)["result"]
    assert requested == [published]
    assert report["catalog"] == published
    assert report["blockers"][0]["code"] == "catalog"
    assert report["blockers"][0]["message"] == "Catalog returned HTTP 404"
