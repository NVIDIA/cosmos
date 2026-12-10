# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from cosmos_toolkit import discovery
from cosmos_toolkit.cli import cli
from cosmos_toolkit.runtime import Runtime


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("COSMOS_PLUGIN_PATH", raising=False)
    monkeypatch.delenv("COSMOS_CATALOG", raising=False)
    monkeypatch.setattr(discovery.metadata, "entry_points", lambda **kwargs: [])
    old_path = list(sys.path)
    yield
    sys.path[:] = old_path
    for name in list(sys.modules):
        if name.startswith("unit_echo"):
            del sys.modules[name]


@pytest.fixture(autouse=True)
def no_server_record(request, monkeypatch: pytest.MonkeyPatch):
    """Jobs read the endpoint's metadata routes before their request. Tests that mock a single
    route opt out of it here; test_endpoint_info.py exercises it with the `server_record` mark."""
    if request.node.get_closest_marker("server_record"):
        return
    from cosmos_toolkit import endpoint_info

    async def skip(*args, **kwargs):
        return None

    monkeypatch.setattr(endpoint_info, "record", skip)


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
