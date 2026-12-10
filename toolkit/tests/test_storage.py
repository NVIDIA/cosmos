# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.jobs import JobStore


def test_management_does_not_open_job_storage(invoke, monkeypatch):
    monkeypatch.setattr(
        "cosmos_toolkit.runtime.Runtime.jobstore",
        property(lambda self: (_ for _ in ()).throw(AssertionError("Must not open job storage"))),
    )
    assert invoke("plugin", "list").exit_code == 0
    assert invoke("plugin", "schema", "--tool", "plugin").exit_code == 0


def test_custom_database_path_survives_async_submission(
    disk, runtime, invoke, monkeypatch, tmp_path
):
    import json

    from test_jobs import wait_terminal

    path = tmp_path / "local" / "jobs.sqlite3"
    monkeypatch.setenv("COSMOS_JOBSTORE_PATH", str(path))
    result = invoke("echo", "--text", "x", "--async")
    assert result.exit_code == 0, result.output
    assert runtime.jobstore.path == path
    assert (
        wait_terminal(runtime.jobstore, json.loads(result.stdout)["job"]["job_id"]).status
        == "completed"
    )
    assert not (runtime.home / "jobs.sqlite3").exists()


@pytest.mark.parametrize("platform", ["linux", "macos"])
@pytest.mark.parametrize("filesystem", ["apfs", "nfs", "smbfs"])
def test_mount_detection_names_database_path_remediation(
    tmp_path, monkeypatch, platform, filesystem
):
    exists, read_text = Path.exists, Path.read_text

    def mounted(self):
        return platform == "linux" if str(self) == "/proc/mounts" else exists(self)

    def mounts(self, *args, **kwargs):
        return (
            f"server / {filesystem} rw 0 0\n"
            if str(self) == "/proc/mounts"
            else read_text(self, *args, **kwargs)
        )

    monkeypatch.setattr(Path, "exists", mounted)
    monkeypatch.setattr(Path, "read_text", mounts)
    monkeypatch.setattr(
        "cosmos_toolkit.jobs.subprocess.run",
        lambda *a, **k: SimpleNamespace(stdout=f"server on / ({filesystem}, local)\n"),
    )
    if filesystem == "apfs":
        JobStore(tmp_path / "jobs.sqlite3")
    else:
        with pytest.raises(ToolkitError, match="COSMOS_JOBSTORE_PATH"):
            JobStore(tmp_path / "jobs.sqlite3")


def test_read_transaction_does_not_block_observations(runtime):
    store = runtime.jobstore
    job, _ = store.create("echo", {})
    with store.connection(write=False) as db:
        db.execute("SELECT * FROM jobs").fetchall()
        assert store.observe(job.job_id, "progress", {"step": 1})


def test_old_records_and_observations_remain_readable(runtime):
    import json

    store = runtime.jobstore
    job, _ = store.create("echo", {})
    with store.connection() as db:
        db.execute("ALTER TABLE observations ADD COLUMN attempt INTEGER NOT NULL DEFAULT 1")
        old = job.model_dump()
        old["attempt"] = 1
        db.execute("UPDATE jobs SET document=? WHERE job_id=?", (json.dumps(old), job.job_id))
    assert store.observe(job.job_id, "progress", {"step": 1})
    assert store.observations(job.job_id)[0]["data"] == {"step": 1}
    assert "attempt" not in store.record(job.job_id)


def test_reused_pid_is_not_signalled(runtime, monkeypatch):
    import os
    import socket

    from cosmos_toolkit import jobs

    store = runtime.jobstore
    job, _ = store.create("echo", {})
    with store.connection() as db:
        job.runner = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started": "previous-process",
        }
        store._save(db, job)
    monkeypatch.setattr(jobs, "process_identity", lambda _: "replacement-process")
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("Do not signal a reused PID"))
    assert store.cancel(job.job_id).status == "cancelled"
