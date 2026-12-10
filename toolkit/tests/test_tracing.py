# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import json
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_toolkit import tracing


def install_exporter(monkeypatch, factory):
    entry = SimpleNamespace(name="test", value=uuid.uuid4().hex, load=lambda: factory)
    monkeypatch.setattr(
        tracing.metadata,
        "entry_points",
        lambda **kw: [entry] if kw.get("group") == "cosmos_toolkit.exporters" else [],
    )


def test_exporter_receives_lifecycle_and_only_safe_observation_metadata(disk, invoke, monkeypatch):
    events = []

    class Exporter:
        def export(self, event):
            events.append(event)

    install_exporter(monkeypatch, Exporter)
    path = disk / "__init__.py"
    path.write_text(
        path.read_text().replace(
            "        return Output(text=",
            '        ctx.observe("progress", {"message":"private-observation"})\n'
            "        return Output(text=",
        )
    )
    response = invoke("echo", "--text", "private-input")
    assert response.exit_code == 0, response.output
    assert tracing.flush_exporters(2)
    names = [event["event"] for event in events]
    assert names == ["job_submitted", "job_start", "observation", "job_end"]
    assert events[-1]["status"] == "completed"
    assert "private-input" not in json.dumps(events)
    assert "private-observation" not in json.dumps(events)


def test_slow_or_failing_exporter_cannot_consume_execution_deadline(disk, invoke, monkeypatch):
    class Exporter:
        def export(self, event):
            time.sleep(0.1)
            raise RuntimeError("private-error")

    install_exporter(monkeypatch, Exporter)
    response = invoke("echo", "--text", "x", "--timeout", "0.05")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["job"]["status"] == "completed"
    assert tracing.flush_exporters(3)


def fake_sdk(events, failing=None):
    @asynccontextmanager
    async def activate(*args):
        events.append("activate")
        if failing == "activate":
            raise RuntimeError("failed activation")
        yield
        events.append("close")

    def push(*args, **kwargs):
        events.append("push")
        if failing == "push":
            raise RuntimeError("failed push")
        return object()

    def pop(*args, **kwargs):
        events.append("pop")
        if failing == "pop":
            raise RuntimeError("failed pop")

    async def flush():
        events.append("flush")
        if failing == "flush":
            raise RuntimeError("failed flush")

    return SimpleNamespace(
        plugin=SimpleNamespace(activate=activate),
        scope=SimpleNamespace(push=push, pop=pop, event=lambda *a, **k: events.append("event")),
        ScopeType=SimpleNamespace(Tool="tool"),
        subscribers=SimpleNamespace(flush_async=flush),
    )


def test_relay_plugin_lifecycle_nesting_and_flush(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "plugins/traces/src"))
    from cosmos_traces import RelayExporter

    config = tmp_path / "relay.toml"
    config.write_text("version=1\n")
    monkeypatch.setenv("COSMOS_RELAY_CONFIG", str(config))
    events = []
    monkeypatch.setitem(sys.modules, "nemo_relay", fake_sdk(events))
    exporter = RelayExporter()

    def event(job, name, parent=None):
        return {
            "job_id": job,
            "parent_id": parent,
            "trace_id": "trace",
            "tool": "echo",
            "event": name,
            "status": "completed",
        }

    exporter.export(event("parent", "job_start"))
    exporter.export(event("child", "job_start", "parent"))
    exporter.export(event("child", "observation", "parent"))
    exporter.export(event("child", "job_end", "parent"))
    exporter.export(event("parent", "job_end"))
    exporter.close()
    assert events == ["activate", "push", "push", "event", "pop", "pop", "flush", "close"]


@pytest.mark.parametrize("failing", ["activate", "push", "pop", "flush"])
def test_relay_plugin_failures_leave_jobs_completed(disk, invoke, tmp_path, monkeypatch, failing):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "plugins/traces/src"))
    from cosmos_traces import RelayExporter

    config = tmp_path / "relay.toml"
    config.write_text("version=1\n")
    monkeypatch.setenv("COSMOS_RELAY_CONFIG", str(config))
    events = []
    monkeypatch.setitem(sys.modules, "nemo_relay", fake_sdk(events, failing))
    install_exporter(monkeypatch, RelayExporter)
    response = invoke("echo", "--text", "x")
    assert response.exit_code == 0, response.output
    assert json.loads(response.stdout)["job"]["status"] == "completed"
    assert tracing.flush_exporters(3)
    assert failing in events
