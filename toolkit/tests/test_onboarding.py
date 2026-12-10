# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.onboarding import register
from cosmos_toolkit.runtime import Config


def test_registration_idempotent_packaged_and_preserves_settings(runtime, tmp_path):
    home = tmp_path / "user"
    settings = home / ".codex" / "config.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text('model = "user-choice"\n')
    first = register(runtime, ["codex", "claude-code"], home)
    second = register(runtime, ["codex", "claude-code"], home)
    assert first == second
    assert len(list((home / ".agents" / "skills").iterdir())) == 1
    for result in first:
        skill = Path(result["skill"])
        assert skill.is_symlink()
        assert (skill / "SKILL.md").is_file()
        assert (
            "site-packages" in result["source"]
            or Path(result["source"]) == Path(__file__).parents[1] / "skills" / "cosmos"
        )
    assert settings.read_text() == 'model = "user-choice"\n'
    assert all(result["permissions_written"] for result in first)
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_partial_registration_rolls_back_and_keeps_existing_skill(runtime, tmp_path):
    home = tmp_path / "user"
    user_skill = home / ".claude" / "skills" / "cosmos"
    user_skill.mkdir(parents=True)
    (user_skill / "SKILL.md").write_text("user's skill")
    with pytest.raises(ToolkitError):
        register(runtime, ["codex", "claude-code"], home)
    assert not (home / ".agents" / "skills" / "cosmos").exists()
    assert (user_skill / "SKILL.md").read_text() == "user's skill"
    assert not (runtime.home / "setup.json").exists()
    assert not (home / ".codex" / "rules" / "cosmos.rules").exists()


def test_user_symlink_is_never_replaced(runtime, tmp_path):
    home = tmp_path / "user"
    target = home / ".agents" / "skills" / "cosmos"
    target.parent.mkdir(parents=True)
    target.symlink_to(tmp_path / "missing-user-directory")
    with pytest.raises(ToolkitError):
        register(runtime, ["codex"], home)
    assert target.is_symlink()
    assert target.readlink() == tmp_path / "missing-user-directory"


def test_setup_registers_harness_and_preserves_tool_settings(
    runtime, tmp_path, monkeypatch, invoke
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user")
    runtime.save(Config(settings={"generate": {"base_url": "http://localhost:8000/v1"}}))
    original = runtime.config_path.read_bytes()

    result = invoke("setup", "--no-install", "--host", "codex", "--local")

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["result"]
    assert Path(data["registrations"][0]["skill"]).is_symlink()
    assert data["framework_serving"].startswith("https://github.com/NVIDIA/cosmos-framework/")
    assert runtime.config_path.read_bytes() == original
    assert not (runtime.home / "jobs.sqlite3").exists()


@pytest.mark.parametrize("source", [None, "/trusted/toolkit.whl"])
def test_setup_uses_installed_environment(invoke, monkeypatch, tmp_path, source):
    from types import SimpleNamespace

    from cosmos_toolkit import onboarding

    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[-2:] == ["tool", "dir"]:
            return SimpleNamespace(returncode=0, stdout=str(tmp_path / "tools") + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(onboarding.shutil, "which", lambda name: "/usr/bin/uv")
    monkeypatch.setattr(onboarding.subprocess, "run", run)
    args = ["setup", "--host", "codex", "--local"]
    if source:
        args.extend(["--source", source])
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    assert calls[0] == ["/usr/bin/uv", "tool", "install", source or "cosmos-toolkit==0.1.0"]
    assert calls[2] == [
        str(tmp_path / "tools" / "cosmos-toolkit" / "bin" / "cosmos"),
        "setup",
        "--no-install",
        "--host",
        "codex",
        "--local",
    ]


def test_claude_permissions_merge_and_rollback_preserve_unrelated_settings(runtime, tmp_path):
    home = tmp_path / "user"
    settings = home / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"model":"keep", "permissions":{"allow":["Read(/workspace/**)"]}}')
    register(runtime, ["claude-code"], home)
    first = json.loads(settings.read_text())
    register(runtime, ["claude-code"], home)
    assert json.loads(settings.read_text()) == first
    assert first["model"] == "keep"
    assert "Read(/workspace/**)" in first["permissions"]["allow"]
    assert "Bash(cosmos:*)" in first["permissions"]["allow"]


def test_setup_checks_without_inference_unless_probe_opted_in(
    disk, runtime, invoke, tmp_path, monkeypatch
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user")
    path = disk / "__init__.py"
    path.write_text(
        path.read_text()
        + """
async def probe(self, ctx, settings):
    from pathlib import Path
    (ctx.runtime.home / "probe-ran").touch()
    return {"ok": True}
Echo.probe = probe
"""
    )
    response = invoke("setup", "--no-install", "--host", "codex")
    assert response.exit_code == 0, response.output
    assert not (runtime.home / "probe-ran").exists()
    response = invoke("setup", "--no-install", "--host", "codex", "--probe")
    assert response.exit_code == 0, response.output
    assert (runtime.home / "probe-ran").exists()
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_permissions_report_only_configured_endpoint_hosts(runtime, tmp_path):
    runtime.save(
        Config(settings={"vlm": {"base_url": "https://private-key@example.test/v1?key=secret"}})
    )
    result = register(runtime, ["codex"], tmp_path / "user")
    network = next(e for e in result[0]["permissions_written"] if e["kind"] == "network")
    assert network["value"] == ["example.test"]
    assert not network["applied"]
    assert "private-key" not in json.dumps(result)
    assert "secret" not in json.dumps(result)
