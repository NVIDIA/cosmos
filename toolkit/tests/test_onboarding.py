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


def test_setup_does_not_guess_a_package_source(invoke):
    result = invoke("setup", "--host", "codex")
    assert result.exit_code == 3
    assert "--source" in json.loads(result.stdout)["error"]["message"]


def test_setup_uses_installed_environment(invoke, monkeypatch, tmp_path):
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
    result = invoke("setup", "--source", "/trusted/toolkit.whl", "--host", "codex", "--local")
    assert result.exit_code == 0, result.output
    assert calls[0] == ["/usr/bin/uv", "tool", "install", "/trusted/toolkit.whl"]
    assert calls[2] == [
        str(tmp_path / "tools" / "cosmos-toolkit" / "bin" / "cosmos"),
        "setup",
        "--no-install",
        "--host",
        "codex",
        "--local",
    ]
