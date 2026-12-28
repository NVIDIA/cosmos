# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from urllib.request import getproxies_environment

import pytest
from click.testing import CliRunner

from cosmos_toolkit import discovery, outputs
from cosmos_toolkit.cli import cli
from cosmos_toolkit.runtime import Runtime


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("COSMOS_PLUGIN_PATH", raising=False)
    monkeypatch.delenv("COSMOS_CATALOG", raising=False)
    # A developer's own endpoint settings would override every test's.
    for name in [n for n in os.environ if n.startswith(("COSMOS_VLM_", "COSMOS_GENERATE_"))]:
        monkeypatch.delenv(name)
    # So would a developer's proxy: tests that need one set it themselves.
    for name in [n for n in os.environ if n.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    # On macOS and Windows, getproxies() also reads the system's proxy settings.
    monkeypatch.setattr(outputs, "getproxies", getproxies_environment)
    monkeypatch.setattr(discovery.metadata, "entry_points", lambda **kwargs: [])
    old_path = list(sys.path)
    yield
    sys.path[:] = old_path
    for name in list(sys.modules):
        if name.startswith("unit_echo"):
            del sys.modules[name]


@pytest.fixture
def expire_deadline(monkeypatch):
    """Advance the running loop past the job deadline only after reaching the intended await."""

    async def expire(_):
        loop = asyncio.get_running_loop()
        clock = loop.time
        monkeypatch.setattr(loop, "time", lambda: clock() + 3600)
        await asyncio.sleep(5)
        raise AssertionError("The job deadline did not cancel the action")

    return expire


@pytest.fixture
def runtime(tmp_path: Path) -> Runtime:
    return Runtime(tmp_path / "home")


@pytest.fixture
def invoke():
    def call(*arguments: str):
        return CliRunner().invoke(cli, list(arguments))

    return call


@pytest.fixture
def disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "plugins"
    package = root / "unit_echo"
    package.mkdir(parents=True)
    (package / discovery.MANIFEST).write_text("""name = "sample"
summary = "Sample echo plugin"
distribution = "sample-echo"
[tools]
echo = "unit_echo:Echo"
""")
    (package / "__init__.py").write_text("""from pydantic import BaseModel
from cosmos_toolkit import Empty, Tool
class Settings(Empty):
    prefix: str = ""
class Input(Empty):
    text: str
    count: int = 1
class Output(Empty):
    text: str
class Echo(Tool):
    name = "echo"
    summary = "Echo input"
    Settings = Settings
    Input = Input
    Output = Output
    async def execute(self, ctx, inputs, settings):
        return Output(text=settings.prefix + inputs.text * inputs.count)
""")
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", str(root))
    return package
