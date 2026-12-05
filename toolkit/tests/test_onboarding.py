# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.onboarding import endpoint_check, register


def test_registration_idempotent_packaged_and_preserves_settings(runtime, tmp_path):
    home = tmp_path / "user"
    settings = home / ".codex" / "config.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text('model = "user-choice"\n')
    first = register(runtime, ["codex", "claude-code"], home)
    second = register(runtime, ["codex", "claude-code"], home)
    assert first == second
    assert len(list((home / ".agents" / "skills").iterdir())) == 1
    checkout_skill = Path(__file__).resolve().parents[1] / "skills/cosmos/SKILL.md"
    for result in first:
        skill = Path(result["skill"])
        assert skill.is_symlink()
        assert (skill / "SKILL.md").read_bytes() == checkout_skill.read_bytes()
        assert (
            "site-packages" in result["source"] or "src/cosmos_toolkit/assets" in result["source"]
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


def mock_endpoint(monkeypatch, response):
    def handler(request):
        assert request.method == "GET"
        assert str(request.url) == "http://localhost:8000/v1/models"
        return response(request) if callable(response) else httpx.Response(200, json=response)

    client = httpx.Client
    monkeypatch.setattr(
        "cosmos_toolkit.onboarding.httpx.Client",
        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_endpoint_metadata_and_secret_references(runtime, tmp_path, monkeypatch, invoke):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user")
    monkeypatch.setenv("UNIT_MODEL_KEY", "never-persist-key")

    def response(request):
        assert request.headers["Authorization"] == "Bearer never-persist-key"
        return httpx.Response(200, json={"data": [{"id": "test-model"}]})

    mock_endpoint(monkeypatch, response)
    arguments = (
        "setup",
        "--no-install",
        "--host",
        "codex",
        "--endpoint",
        "http://localhost:8000/v1",
        "--model",
        "test-model",
        "--api-key-env",
        "UNIT_MODEL_KEY",
        "--local",
    )
    for _ in range(2):
        result = invoke(*arguments)
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)["result"]
        assert data["endpoint"]["ready"]
        assert not data["endpoint"]["inference_verified"]
    assert runtime.config().endpoints["local"]["api_key"] == {"env": "UNIT_MODEL_KEY"}
    assert "never-persist-key" not in runtime.config_path.read_text()
    assert not (runtime.home / "jobs.sqlite3").exists()


@pytest.mark.parametrize("status,code", [(401, "auth"), (500, "endpoint"), (302, "endpoint")])
def test_endpoint_blockers_no_inference(monkeypatch, status, code):
    mock_endpoint(monkeypatch, lambda request: httpx.Response(status))
    result = endpoint_check("http://localhost:8000/v1", "test-model")
    assert not result["ready"]
    assert result["blockers"][0]["code"] == code
    assert result["blockers"][0]["next_action"]


def test_endpoint_missing_model_and_key(monkeypatch):
    mock_endpoint(monkeypatch, {"data": [{"id": "other"}]})
    assert endpoint_check("http://localhost:8000/v1", "missing")["blockers"][0]["code"] == "model"
    assert (
        endpoint_check("http://localhost:8000/v1", "other", "UNSET_UNIT_KEY")["blockers"][0]["code"]
        == "secret"
    )
    with pytest.raises(ToolkitError):
        endpoint_check("https://secret:credential@example.com/v1", "other")


def test_failed_endpoint_setup_reports_blocker_and_keeps_config(
    runtime, tmp_path, monkeypatch, invoke
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user")
    mock_endpoint(monkeypatch, {"data": []})
    result = invoke(
        "setup",
        "--no-install",
        "--host",
        "codex",
        "--endpoint",
        "http://localhost:8000/v1",
        "--model",
        "missing",
    )
    assert result.exit_code == 3
    assert not json.loads(result.stdout)["ok"]
    assert not runtime.config_path.exists()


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
