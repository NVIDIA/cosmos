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


def test_conditional_writes_race_and_old_attempt_is_fenced(runtime):
    store = runtime.jobstore
    job, _ = store.create("workflow", {})

    def finish(status):
        return JobStore(store.path).finish(job.job_id, 1, status).status

    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(finish, ["failed", "cancelled"]))
    assert len(set(statuses)) == 1
    with ThreadPoolExecutor(2) as pool:
        winners = list(pool.map(lambda _: JobStore(store.path).resume(job.job_id)[1], range(2)))
    assert sorted(winners) == [False, True]
    assert store.get(job.job_id).attempt == 2
    assert store.finish(job.job_id, 1, "completed", result={"stale": True}).status == "running"
    assert not store.observe(job.job_id, 1, "progress", {"stale": True})
    assert store.observe(job.job_id, 2, "progress", {"step": 1}, "step:2:1")
    assert not store.observe(job.job_id, 2, "progress", {"step": 2}, "step:2:1")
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


def test_claim_live_dead_and_remote_runners(runtime, monkeypatch):
    from cosmos_toolkit import jobs

    store = runtime.jobstore
    job, _ = store.create("echo", {})
    assert store.claim(job.job_id, 1)
    assert not store.claim(job.job_id, 1)
    monkeypatch.setattr(jobs, "runner_alive", lambda runner: False)
    assert store.claim(job.job_id, 1)
    monkeypatch.setattr(jobs, "runner_alive", lambda runner: True)
    assert not store.claim(job.job_id, 1)


def make_slow(disk, *, remote=False, confirmed=False):
    code = (
        (disk / "__init__.py")
        .read_text()
        .replace("from pydantic", "import asyncio\nfrom pydantic", 1)
    )
    if not remote:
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
    while not runtime.jobstore.dispatched(runtime.jobstore.get(job["job_id"])):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    os.kill(job["runner"]["pid"], signal.SIGKILL)
    assert wait_terminal(runtime.jobstore, job["job_id"]).status == "unknown"
    assert runtime.jobstore.observations(job["job_id"])


def test_async_survives_submitter_exit_and_uses_frozen_settings(disk, runtime, monkeypatch):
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
def test_execution_timeout_differs_from_wait(
    disk, runtime, invoke, remote, status, expire_deadline, monkeypatch
):
    import asyncio

    sleep = asyncio.sleep

    async def wait(seconds):
        await (expire_deadline(seconds) if seconds == 30 else sleep(seconds))

    monkeypatch.setattr(asyncio, "sleep", wait)
    make_slow(disk, remote=remote)
    response = invoke("echo", "--text", "x", "--timeout", "60")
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
    code = path.read_text().replace(
        "        return Output(text=",
        "        from cosmos_toolkit.dispatch import execute\n"
        "        await execute(ctx.runtime, 'plugin', 'list')\n"
        "        return Output(text=",
    )
    path.write_text(code)
    asyncio.run(execute(runtime, "echo", inputs={"text": "x"}))
    jobs = runtime.jobstore.list()
    parent = next(j for j in jobs if j.type == "echo")
    child = next(j for j in jobs if j.type == "plugin.list")
    assert child.parent_id == parent.job_id
    assert child.trace_id == parent.trace_id


@pytest.fixture
def resumable_echo(disk):
    (
        disk / "__init__.py"
    ).write_text("""from cosmos_toolkit import Action, Empty, Tool, ToolkitError
class Input(Empty):
    text: str
    image: str = "https://media.test/image?token=resume-test"
class Output(Empty):
    text: str
async def run(ctx, inputs, settings):
    assert inputs.image == "https://media.test/image?token=resume-test"
    ctx.observe("progress", {"step": "downloaded"})
    raise ToolkitError("interrupted", "Try explicit resume")
async def resume(ctx, inputs, settings):
    assert any(o["data"].get("step") == "downloaded" for o in ctx.jobstore.observations(ctx.job_id))
    assert inputs.image == "https://media.test/image?token=resume-test"
    return Output(text=inputs.text)
class Echo(Tool):
    name = "echo"
    summary = "Resumable example"
    help_epilog = "Resume interrupted jobs with cosmos jobs resume."
    actions = {"run": Action(Input, Output, run, resume=resume)}
""")


def test_named_action_help_shows_tool_epilog_without_creating_jobs(resumable_echo, runtime, invoke):
    for args in (("echo", "--help"), ("echo", "run", "--help")):
        result = invoke(*args)
        assert result.exit_code == 0, result.output
        assert "Resume interrupted jobs with cosmos jobs resume." in result.output
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_explicit_resume_continues_same_job_and_retains_observations(
    resumable_echo, runtime, invoke
):
    response = invoke("echo", "run", "--text", "x")
    assert response.exit_code == 1
    job_id = json.loads(response.stdout)["job"]["job_id"]
    payload(invoke("jobs", "resume", job_id))
    job = wait_terminal(runtime.jobstore, job_id)
    assert job.status == "completed"
    assert job.attempt == 2
    assert "resume-test" not in response.output
    assert not list((runtime.home / "job-urls").iterdir())
    assert job.result == {"text": "x"}
    assert len(runtime.jobstore.list()) == 1
    assert any(o["attempt"] == 1 for o in runtime.jobstore.observations(job_id))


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


def test_url_credentials_stay_out_of_jobs_and_do_not_collapse_requests(runtime):
    store = runtime.jobstore
    image = "https://media.test/frame.png?sig=private-image&expires=9"
    endpoint = "https://user:private-pass@model.test/v1?token=private-endpoint"
    block = {"image_url": {"url": image}}
    inputs = {"messages": [{"content": [block]}], "text": "https://public.test/ok"}
    snapshot = {"inputs": inputs, "settings": {"endpoint": endpoint}}
    job, created = store.create("chat", snapshot, key="same", timeout=30)
    assert created and store.execution_input(store.get(job.job_id)) == snapshot
    assert job.input["inputs"]["text"] == inputs["text"]
    assert store.create("chat", snapshot, key="same", timeout=30)[1] is False
    with pytest.raises(ToolkitError, match="different input"):
        store.create(
            "chat", {**snapshot, "settings": {"endpoint": endpoint + "2"}}, key="same", timeout=30
        )
    folder = runtime.home / "job-urls"
    (private,) = folder.iterdir()
    assert private.stat().st_mode & 0o777 == 0o600
    assert folder.stat().st_mode & 0o777 == 0o700
    store.observe(job.job_id, 1, "source", block)
    store.finish(job.job_id, 1, "failed", error={"details": {"message": f"Rejected {endpoint}"}})
    assert not private.exists()
    for content in (
        json.dumps(store.record(job.job_id)),
        store.path.read_bytes().decode(errors="ignore"),
    ):
        assert all(s not in content for s in ("private-image", "private-pass", "private-endpoint"))


def test_missing_or_changed_url_file_fails_closed(runtime):
    store = runtime.jobstore
    job, _ = store.create("chat", {"image": "https://example.test/img?sig=original"})
    (path,) = (runtime.home / "job-urls").iterdir()
    path.write_text(path.read_text().replace("original", "changed"))
    with pytest.raises(ToolkitError, match="protected job URLs"):
        store.execution_input(job)
    path.unlink()
    with pytest.raises(ToolkitError, match="protected job URLs"):
        store.execution_input(job)


def test_url_with_unescaped_space_in_a_filename(runtime):
    store = runtime.jobstore
    url = "https://media.test/clip 1.mp4?token=private-media"
    job, _ = store.create("chat", {"video": url})
    assert "private-media" not in json.dumps(store.record(job.job_id))
    assert store.execution_input(job)["video"] == url
    store.finish(job.job_id, 1, "completed", result={"nested": [{"video": url}]})
    assert "private-media" not in json.dumps(store.record(job.job_id))
