# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local durable execution facts. SQLite serializes conditional writes across processes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field

from .contracts import Empty, ToolkitError

Status = Literal["running", "completed", "failed", "cancelled", "unknown"]
TERMINAL = {"completed", "failed", "cancelled", "unknown"}


def process_identity(pid: int) -> str | None:
    """Start time guards against PID reuse. Never infer death on permission failure."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return "inaccessible"
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, check=True
        )
        return result.stdout.strip() or "inaccessible"
    except (OSError, subprocess.SubprocessError):
        return "inaccessible"


def runner_identity() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "started": process_identity(os.getpid()),
    }


def runner_alive(runner: dict[str, Any]) -> bool:
    if runner["host"] != socket.gethostname():
        return True
    identity = process_identity(runner["pid"])
    return identity is not None and (
        identity == "inaccessible" or identity == runner.get("started")
    )


class Job(Empty):
    model_config = ConfigDict(extra="ignore")  # Read pre-release records with retired fields.
    job_id: str
    trace_id: str
    parent_id: str | None = None
    type: str
    status: Status = "running"
    input: dict[str, Any]
    result: Any = None
    error: dict[str, Any] | None = None
    runner: dict[str, Any] | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    deadline: float | None = None
    timeout: float | None = None
    idempotency_key: str | None = None
    fingerprint: str


class JobStore:
    """One host, local disk only; jobs and observations are facts, never pickled code."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Refuse known network filesystems on Linux and macOS before enabling WAL.
        if Path("/proc/mounts").exists():
            mounts = [line.split() for line in Path("/proc/mounts").read_text().splitlines()]
            resolved = path.resolve()
            matching = [m for m in mounts if len(m) > 2 and resolved.is_relative_to(m[1])]
            filesystem = max(matching, key=lambda m: len(m[1]))[2] if matching else ""
        else:
            try:
                probe = subprocess.run(["/sbin/mount"], capture_output=True, text=True, check=True)
                matching = []
                for line in probe.stdout.splitlines():
                    _, separator, rest = line.partition(" on ")
                    mountpoint, _, options = rest.rpartition(" (")
                    if separator and mountpoint and path.resolve().is_relative_to(mountpoint):
                        matching.append((mountpoint, options.split(",")[0].rstrip(")")))
                filesystem = max(matching, key=lambda m: len(m[0]))[1] if matching else ""
            except (OSError, subprocess.SubprocessError) as exc:
                raise ToolkitError(
                    "configuration", "Cannot verify local job storage filesystem", 3
                ) from exc
        if not filesystem:
            raise ToolkitError("configuration", "Cannot verify local job storage filesystem", 3)
        if filesystem in {"nfs", "nfs4", "smbfs", "cifs", "fuse.sshfs", "9p"}:
            raise ToolkitError(
                "configuration",
                "Job storage requires a local disk; set COSMOS_JOBSTORE_PATH "
                "or jobstore.path to a local database path",
                3,
            )
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.fchmod(descriptor, 0o600)
        os.close(descriptor)
        with contextlib.closing(sqlite3.connect(path, timeout=10, isolation_level=None)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, document TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS observations (
                    job_id TEXT NOT NULL, record_id TEXT NOT NULL,
                    record_type TEXT NOT NULL, data TEXT NOT NULL, created_at REAL NOT NULL,
                    PRIMARY KEY (job_id, record_id), FOREIGN KEY(job_id) REFERENCES jobs(job_id)
                );
            """)

    @contextlib.contextmanager
    def connection(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def create(
        self,
        kind: str,
        snapshot: dict[str, Any],
        *,
        key: str | None = None,
        parent_id: str | None = None,
        timeout: float | None = None,
    ) -> tuple[Job, bool]:
        fingerprint = hashlib.sha256(
            json.dumps([kind, snapshot, parent_id, timeout], sort_keys=True).encode()
        ).hexdigest()
        with self.connection() as db:
            if key is not None:
                row = db.execute(
                    "SELECT document FROM jobs WHERE idempotency_key=?", (key,)
                ).fetchone()
                if row:
                    job = Job.model_validate_json(row[0])
                    if job.fingerprint != fingerprint:
                        raise ToolkitError(
                            "invalid_input", "Idempotency key has different input/settings", 2
                        )
                    return job, False
            parent = self._get(db, parent_id) if parent_id else None
            job = Job(
                job_id=uuid.uuid4().hex,
                trace_id=parent.trace_id if parent else uuid.uuid4().hex,
                parent_id=parent_id,
                type=kind,
                input=snapshot,
                fingerprint=fingerprint,
                idempotency_key=key,
                deadline=time.time() + timeout if timeout else None,
                timeout=timeout,
            )
            db.execute(
                "INSERT INTO jobs VALUES (?, ?, ?)", (job.job_id, key, job.model_dump_json())
            )
            return job, True

    @staticmethod
    def _get(db: sqlite3.Connection, job_id: str) -> Job:
        row = db.execute("SELECT document FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row:
            raise ToolkitError("not_found", f"No job {job_id!r}", 5)
        return Job.model_validate_json(row[0])

    @staticmethod
    def _save(db: sqlite3.Connection, job: Job) -> Job:
        job.updated_at = time.time()
        db.execute("UPDATE jobs SET document=? WHERE job_id=?", (job.model_dump_json(), job.job_id))
        return job

    def get(self, job_id: str) -> Job:
        with self.connection(write=False) as db:
            return self._get(db, job_id)

    def list(self, limit: int = 100) -> list[Job]:
        with self.connection(write=False) as db:
            return [
                Job.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT document FROM jobs ORDER BY rowid DESC LIMIT ?", (limit,)
                )
            ]

    def set_runner(self, job_id: str) -> bool:
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status != "running":
                return False
            if job.runner and runner_alive(job.runner):
                return False
            job.runner = runner_identity()
            self._save(db, job)
            return True

    def finish(self, job_id: str, status: Status, **changes: Any) -> Job:
        if status not in TERMINAL:
            raise ValueError("finish requires a terminal state")
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status == "running":
                job.status = status
                job.runner = None
                for name in ("result", "error"):
                    if name in changes:
                        setattr(job, name, changes[name])
                self._save(db, job)
            return job

    def observe(
        self,
        job_id: str,
        kind: str,
        data: dict[str, Any],
        record_id: str | None = None,
    ) -> bool:
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status != "running":
                return False
            columns = "job_id, record_id, record_type, data, created_at"
            values = (job_id, record_id or uuid.uuid4().hex, kind, json.dumps(data), time.time())
            # Preserve facts in pre-release databases that still have the old NOT NULL column.
            if "attempt" in {row[1] for row in db.execute("PRAGMA table_info(observations)")}:
                columns += ", attempt"
                values += (1,)
            placeholders = ",".join("?" for _ in values)
            cursor = db.execute(
                f"INSERT OR IGNORE INTO observations ({columns}) VALUES ({placeholders})",
                values,
            )
            return cursor.rowcount == 1

    def observations(self, job_id: str) -> list[dict[str, Any]]:
        with self.connection(write=False) as db:
            self._get(db, job_id)
            return [
                {
                    "record_id": r[0],
                    "record_type": r[1],
                    "data": json.loads(r[2]),
                    "created_at": r[3],
                }
                for r in db.execute(
                    "SELECT record_id, record_type, data, created_at FROM observations "
                    "WHERE job_id=? ORDER BY rowid",
                    (job_id,),
                )
            ]

    @staticmethod
    def _dispatched(db: sqlite3.Connection, job_id: str) -> bool:
        return (
            db.execute(
                "SELECT 1 FROM observations WHERE job_id=? AND record_type='dispatch' LIMIT 1",
                (job_id,),
            ).fetchone()
            is not None
        )

    def dispatched(self, job: Job) -> bool:
        with self.connection(write=False) as db:
            return self._dispatched(db, job.job_id)

    def cancel(self, job_id: str, *, force: bool = False) -> Job:
        import signal

        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status != "running":
                return job
            if not force and job.runner:
                if job.runner["host"] != socket.gethostname():
                    raise ToolkitError(
                        "remote_runner",
                        "Runner is on another host; use jobs cancel --force to record unknown",
                    )
                if runner_alive(job.runner):
                    try:
                        os.kill(job.runner["pid"], signal.SIGTERM)
                        return job
                    except ProcessLookupError:
                        pass
                    except PermissionError as exc:
                        raise ToolkitError(
                            "runner_signal",
                            "Cannot signal runner; use jobs cancel --force to record unknown",
                        ) from exc
            job.status = "unknown" if force or self._dispatched(db, job_id) else "cancelled"
            job.error = {
                "code": "unknown" if force else "cancelled",
                "message": "Operator recorded an uncertain outcome"
                if force
                else "Runner is stopped",
            }
            job.runner = None
            return self._save(db, job)

    def reconcile(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status == "running" and job.runner and not runner_alive(job.runner):
            return self.finish(
                job_id,
                "unknown",
                error={
                    "code": "runner_lost",
                    "message": "Runner exited; outcome cannot be confirmed",
                },
            )
        # Cover a launcher crash before ownership was claimed, without racing startup.
        if job.status == "running" and job.runner is None and time.time() - job.updated_at > 30:
            return self.finish(
                job_id,
                "unknown",
                error={
                    "code": "runner_lost",
                    "message": "No runner claimed this job",
                },
            )
        return job

    def record(self, job_id: str) -> dict[str, Any]:
        job = self.reconcile(job_id)
        return {
            **job.model_dump(exclude={"fingerprint"}),
            "observations": self.observations(job_id),
        }
