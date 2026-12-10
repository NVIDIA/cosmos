# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.dispatch import execute
from cosmos_toolkit.jobs import JobStore


def payload(response):
    assert response.exit_code == 0, response.output
    return json.loads(response.stdout)


def wait_terminal(store, job_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = store.reconcile(job_id)
        if job.status != "running":
            return job
        time.sleep(0.05)
    pytest.fail("Runner did not stop")


def test_idempotency_and_snapshot(disk, runtime, invoke, monkeypatch):
    one = payload(invoke("echo", "--text", "x", "--idempotency-key", "same"))
    two = payload(invoke("echo", "--text", "x", "--idempotency-key", "same"))
    assert one["job"]["job_id"] == two["job"]["job_id"]
    assert one["result"] == two["result"] == {"text": "x"}
    assert len(runtime.jobstore.list()) == 1
    assert invoke("echo", "--text", "changed", "--idempotency-key", "same").exit_code == 2
    monkeypatch.setenv("COSMOS_ECHO_PREFIX", "new:")
    assert invoke("echo", "--text", "x", "--idempotency-key", "same").exit_code == 2
    assert runtime.jobstore.list()[0].input["settings"] == {"prefix": ""}


def test_rejected_calls_and_readiness_create_no_jobs(disk, runtime, invoke):
    assert invoke("echo", "--count", "bad").exit_code == 2
    assert invoke("echo", "--help").exit_code == 0
    assert payload(invoke("echo", "--check"))["result"]["ready"]
    response = invoke("echo", "--probe")
    assert response.exit_code == 3
    assert json.loads(response.stdout)["result"]["blockers"][0]["code"] == "probe_unavailable"
    assert not (runtime.home / "jobs.sqlite3").exists()
    assert not (runtime.home / "traces").exists()


def test_terminal_writes_race_and_observations_deduplicate(runtime):
    store = runtime.jobstore
    job, _ = store.create("echo", {})
    assert store.observe(job.job_id, "progress", {"step": 1}, "step:1")
    assert not store.observe(job.job_id, "progress", {"step": 2}, "step:1")
    with ThreadPoolExecutor(2) as pool:
        statuses = list(
            pool.map(
                lambda status: JobStore(store.path).finish(job.job_id, status).status,
                ["failed", "cancelled"],
            )
        )
    assert len(set(statuses)) == 1
    assert not store.observe(job.job_id, "progress", {"late": True})
    assert store.observations(job.job_id)[0]["data"] == {"step": 1}


def test_idempotent_submissions_race(runtime):
    store = runtime.jobstore

    def create(_):
        job, created = JobStore(store.path).create("echo", {"text": "x"}, key="race")
        return job.job_id, created

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(create, range(2)))
    assert len({r[0] for r in results}) == 1
    assert sum(r[1] for r in results) == 1
    with pytest.raises(ToolkitError):
        store.create("echo", {"text": "changed"}, key="race")


def test_runner_conditional_write_requires_dead_or_unset_process(runtime, monkeypatch):
    from cosmos_toolkit import jobs

    store = runtime.jobstore
    job, _ = store.create("echo", {})
    assert store.set_runner(job.job_id)
    assert not store.set_runner(job.job_id)
    monkeypatch.setattr(jobs, "runner_alive", lambda runner: False)
    assert store.set_runner(job.job_id)
    monkeypatch.setattr(jobs, "runner_alive", lambda runner: True)
    assert not store.set_runner(job.job_id)


def make_slow(disk, *, remote=False, confirmed=False):
    code = (
        (disk / "__init__.py")
        .read_text()
        .replace("from pydantic", "import asyncio\nfrom pydantic", 1)
    )
    if remote:
        code = code.replace("    local_only = True", "    local_only = False")
    else:
        code = code.replace('    name = "echo"', '    name = "echo"\n    local_only = True')
    old = "        return Output(text=settings.prefix + inputs.text * inputs.count)"
    new = "        ctx.observe('progress', {'step': 1, 'total': 2})\n"
    if remote:
        new += "        ctx.backend_request()\n        ctx.backend_request('backend-123')\n"
    new += (
        "        try:\n            await asyncio.sleep(30)\n"
        "        except asyncio.CancelledError:\n"
    )
    if confirmed:
        new += "            ctx.cancellation_confirmed()\n"
    new += "            raise\n        return Output(text=inputs.text)"
    (disk / "__init__.py").write_text(code.replace(old, new))


@pytest.mark.parametrize(
    "remote,confirmed,status",
    [(False, False, "cancelled"), (True, False, "unknown"), (True, True, "cancelled")],
)
def test_detached_cancel_is_honest(disk, runtime, invoke, remote, confirmed, status):
    make_slow(disk, remote=remote, confirmed=confirmed)
    record = payload(invoke("echo", "--text", "slow", "--async"))["job"]
    assert record["status"] == "running"
    job_id = record["job_id"]
    deadline = time.monotonic() + 5
    while not runtime.jobstore.observations(job_id) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert invoke("jobs", "wait", job_id, "--timeout", "0").exit_code == 4
    payload(invoke("jobs", "cancel", job_id))
    assert wait_terminal(runtime.jobstore, job_id).status == status
    record = payload(invoke("jobs", "get", job_id))["result"]
    if remote:
        assert any(
            o["data"].get("backend_request_id") == "backend-123" for o in record["observations"]
        )
    assert payload(invoke("jobs", "cancel", job_id))["result"]["status"] == status


def test_killed_runner_is_unknown_and_keeps_backend_id(disk, runtime, invoke):
    make_slow(disk, remote=True)
    job = payload(invoke("echo", "--text", "slow", "--async"))["job"]
    deadline = time.monotonic() + 5
    while not any(
        o["data"].get("backend_request_id") == "backend-123"
        for o in runtime.jobstore.observations(job["job_id"])
    ):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    os.kill(job["runner"]["pid"], signal.SIGKILL)
    assert wait_terminal(runtime.jobstore, job["job_id"]).status == "unknown"
    assert any(
        o["data"].get("backend_request_id") == "backend-123"
        for o in runtime.jobstore.observations(job["job_id"])
    )


def test_async_survives_submitter_exit(disk, runtime, monkeypatch):
    code = (
        (disk / "__init__.py")
        .read_text()
        .replace("from pydantic", "import asyncio\nfrom pydantic", 1)
    )
    code = code.replace(
        "        return Output(text=",
        "        await asyncio.sleep(0.3)\n        return Output(text=",
    )
    (disk / "__init__.py").write_text(code)
    monkeypatch.setenv("COSMOS_ECHO_PREFIX", "original:")
    result = subprocess.run(
        [sys.executable, "-m", "cosmos_toolkit", "echo", "--text", "x", "--async"],
        text=True,
        capture_output=True,
        check=True,
    )
    record = json.loads(result.stdout)["job"]
    monkeypatch.setenv("COSMOS_ECHO_PREFIX", "changed:")
    job = wait_terminal(runtime.jobstore, record["job_id"])
    assert job.status == "completed"
    assert job.result == {"text": "original:x"}


@pytest.mark.parametrize("remote,status", [(False, "failed"), (True, "unknown")])
def test_execution_timeout_differs_from_wait(disk, runtime, invoke, remote, status):
    make_slow(disk, remote=remote)
    response = invoke("echo", "--text", "x", "--timeout", "0.2")
    assert response.exit_code == 9
    job = runtime.jobstore.list()[0]
    assert job.status == status
    assert job.error["code"] == "timeout"


def test_trace_has_metadata_only_and_exporter_failure_isolated(disk, runtime, invoke, monkeypatch):
    monkeypatch.setenv("COSMOS_RELAY_CONFIG", "/missing/relay-config.toml")
    record = payload(invoke("echo", "--text", "private-prompt"))["job"]
    text = (runtime.home / "traces" / (record["job_id"] + ".jsonl")).read_text()
    assert "private-prompt" not in text
    events = [json.loads(line) for line in text.splitlines()]
    assert events[0]["event"] == "job_submitted"
    assert events[1]["event"] == "job_start"
    assert events[-1]["event"] == "job_end"
    assert all(
        e["job_id"] == record["job_id"] and e["trace_id"] == record["trace_id"] for e in events
    )


def test_cancel_other_host_never_signals(runtime, monkeypatch):
    from cosmos_toolkit.execution import cancel

    store = runtime.jobstore
    job, _ = store.create("echo", {})
    with store.connection() as db:
        job.runner = {"pid": 123, "host": socket.gethostname() + "-other", "started": "old"}
        store._save(db, job)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("Must not signal foreign runner"))
    with pytest.raises(ToolkitError, match="host"):
        cancel(runtime, job.job_id)


def test_resume_atomic_rejected_and_missing_job(disk, invoke):
    job = payload(invoke("echo", "--text", "x"))["job"]
    assert invoke("jobs", "resume", job["job_id"]).exit_code == 2
    assert invoke("jobs", "get", "missing").exit_code == 5


def test_nested_calls_share_trace_and_parent(disk, runtime):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text().replace(
            "        return Output(text=",
            "        if inputs.count > 1:\n"
            "            from cosmos_toolkit.dispatch import execute\n"
            '            await execute(ctx.runtime, "echo", '
            'inputs={"text": inputs.text, "count": 1})\n'
            "        return Output(text=",
        )
    )
    asyncio.run(execute(runtime, "echo", inputs={"text": "x", "count": 2}))
    jobs = runtime.jobstore.list()
    parent = next(j for j in jobs if j.parent_id is None)
    child = next(j for j in jobs if j.parent_id is not None)
    assert child.parent_id == parent.job_id
    assert child.trace_id == parent.trace_id


def test_runner_launch_failure_records_failed(disk, runtime, invoke, monkeypatch):
    from cosmos_toolkit import execution

    monkeypatch.setattr(execution, "spawn_runner", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    response = invoke("echo", "--text", "x", "--async")
    assert response.exit_code == 1
    job = runtime.jobstore.list()[0]
    assert job.status == "failed"
    assert job.error["code"] == "runner_start"


def test_secret_settings_are_references_not_values(disk, runtime, invoke, monkeypatch):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text()
        .replace("from pydantic import BaseModel", "from pydantic import BaseModel, SecretStr")
        .replace('prefix: str = ""', 'prefix: str = ""\n    token: SecretStr')
    )
    monkeypatch.setenv("COSMOS_ECHO_TOKEN", "do-not-store-credential")
    response = payload(invoke("echo", "--text", "x"))
    snapshot = response["job"]["input"]["settings"]
    assert snapshot["token"] == {"$cosmos_secret": {"field": "token", "source": "env"}}
    assert "do-not-store-credential" not in json.dumps(response)
    assert b"do-not-store-credential" not in runtime.jobstore.path.read_bytes()


@pytest.mark.parametrize("annotation", ["SecretStr", "SecretBytes"])
@pytest.mark.parametrize("value", ['{"type":"service_account"}', '["credential"]'])
@pytest.mark.parametrize("detached", [False, True])
def test_json_shaped_secret_survives_restore(
    disk, runtime, invoke, monkeypatch, annotation, value, detached
):
    path = disk / "__init__.py"
    expected = value.encode() if annotation == "SecretBytes" else value
    path.write_text(
        path.read_text()
        .replace("from pydantic import BaseModel", f"from pydantic import BaseModel, {annotation}")
        .replace('prefix: str = ""', f'prefix: str = ""\n    token: {annotation}')
        .replace(
            "return Output(text=settings.prefix + inputs.text * inputs.count)",
            f'return Output(text="accepted" if settings.token.get_secret_value() == {expected!r}'
            ' else "wrong")',
        )
    )
    monkeypatch.setenv("COSMOS_ECHO_TOKEN", value)
    args = ["echo", "--text", "x"] + (["--async"] if detached else [])
    response = payload(invoke(*args))
    job = wait_terminal(runtime.jobstore, response["job"]["job_id"])
    assert job.status == "completed"
    assert job.result == {"text": "accepted"}
    assert value not in json.dumps(job.input)


def test_detached_runner_acknowledges_before_slow_plugin_import(disk, runtime, invoke, monkeypatch):
    from cosmos_toolkit.discovery import resolve

    path = disk / "__init__.py"
    path.write_text(
        'import os,time\nif os.environ.get("COSMOS_SLOW_IMPORT") == "1": time.sleep(6)\n'
        + path.read_text()
    )
    resolve(runtime, "echo")
    monkeypatch.setenv("COSMOS_SLOW_IMPORT", "1")
    started = time.monotonic()
    response = payload(invoke("echo", "--text", "cold", "--async"))
    assert time.monotonic() - started < 5
    job = wait_terminal(runtime.jobstore, response["job"]["job_id"])
    assert job.status == "completed"
    assert job.result == {"text": "cold"}


def test_cancel_and_runner_attachment_are_atomic(runtime, monkeypatch):
    store = runtime.jobstore
    original_kill = os.kill
    signals = []

    def kill(pid, sig):
        if sig == 0:
            return original_kill(pid, sig)
        signals.append((pid, sig))

    monkeypatch.setattr(os, "kill", kill)
    for _ in range(8):
        job, _ = store.create("echo", {})
        with ThreadPoolExecutor(2) as pool:
            attached = pool.submit(store.set_runner, job.job_id)
            cancelled = pool.submit(store.cancel, job.job_id)
            owns_runner, result = attached.result(), cancelled.result()
        assert not (owns_runner and result.status == "cancelled")
        if owns_runner:
            assert signals[-1] == (os.getpid(), signal.SIGTERM)
        else:
            assert result.status == "cancelled"


def test_force_cancel_foreign_runner_records_unknown(runtime, invoke):
    store = runtime.jobstore
    job, _ = store.create("echo", {})
    with store.connection() as db:
        job.runner = {"pid": 123, "host": "previous-container-host", "started": "old"}
        store._save(db, job)
    assert invoke("jobs", "cancel", job.job_id).exit_code == 1
    result = payload(invoke("jobs", "cancel", "--force", job.job_id))["result"]
    assert result["status"] == "unknown"
    assert result["runner"] is None


def test_sigterm_still_cancels_parent_after_nested_call(disk, runtime, invoke):
    path = disk / "__init__.py"
    code = path.read_text().replace("from pydantic", "import asyncio\nfrom pydantic", 1)
    code = code.replace('    name = "echo"', '    name = "echo"\n    local_only = True')
    code = code.replace(
        "        return Output(text=",
        """        if inputs.count > 1:
            from cosmos_toolkit.dispatch import execute
            await execute(ctx.runtime, "echo", inputs={"text": inputs.text, "count": 1})
            ctx.observe("progress", {"child_done": True})
            await asyncio.sleep(30)
        return Output(text=""",
    )
    path.write_text(code)
    record = payload(invoke("echo", "--text", "x", "--count", "2", "--async"))["job"]
    deadline = time.monotonic() + 5
    while not any(
        o["data"].get("child_done") for o in runtime.jobstore.observations(record["job_id"])
    ):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    os.kill(record["runner"]["pid"], signal.SIGTERM)
    assert wait_terminal(runtime.jobstore, record["job_id"]).status == "cancelled"


def test_runner_uses_submitted_settings_with_a_different_child_environment(
    disk, runtime, invoke, monkeypatch
):
    from cosmos_toolkit import execution

    spawn = execution.spawn_runner

    def altered_environment(*args, **kwargs):
        kwargs["env"]["COSMOS_ECHO_PREFIX"] = "child:"
        return spawn(*args, **kwargs)

    monkeypatch.setattr(execution, "spawn_runner", altered_environment)
    monkeypatch.setenv("COSMOS_ECHO_PREFIX", "submitted:")
    response = payload(invoke("echo", "--text", "x", "--async"))
    assert wait_terminal(runtime.jobstore, response["job"]["job_id"]).result == {
        "text": "submitted:x"
    }


def test_sync_idempotent_reattachment_never_returns_job_as_tool_output(disk, runtime, invoke):
    make_slow(disk)
    first = payload(invoke("echo", "--text", "x", "--async", "--idempotency-key", "active"))
    job_id = first["job"]["job_id"]
    try:
        response = invoke("echo", "--text", "x", "--idempotency-key", "active")
        assert response.exit_code == 4
        data = json.loads(response.stdout)
        assert data["error"]["code"] == "running"
        assert data["job"]["job_id"] == job_id
        assert "result" not in data
    finally:
        invoke("jobs", "cancel", job_id)
        wait_terminal(runtime.jobstore, job_id)
