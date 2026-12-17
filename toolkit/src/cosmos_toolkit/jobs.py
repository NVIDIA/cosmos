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

from pydantic import Field

from .contracts import Empty, ToolkitError
from .job_urls import redact_urls, restore_urls
from .runtime import atomic_write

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
    job_id: str
    trace_id: str
    parent_id: str | None = None
    type: str
    status: Status = "running"
    input: dict[str, Any]
    result: Any = None
    error: dict[str, Any] | None = None
    runner: dict[str, Any] | None = None
    attempt: int = 1
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    deadline: float | None = None
    # Preserve integer defaults across JSON reloads for the original request fingerprint.
    timeout: float | int | None = None
    idempotency_key: str | None = None
    fingerprint: str
    private_urls: Literal["execution", "resume"] | None = None


def _fingerprint(kind, snapshot, parent_id, timeout) -> str:
    return hashlib.sha256(
        json.dumps([kind, snapshot, parent_id, timeout], sort_keys=True).encode()
    ).hexdigest()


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
            raise ToolkitError("configuration", "Job storage requires a local disk", 3)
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
                    job_id TEXT NOT NULL, record_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                    record_type TEXT NOT NULL, data TEXT NOT NULL, created_at REAL NOT NULL,
                    PRIMARY KEY (job_id, record_id), FOREIGN KEY(job_id) REFERENCES jobs(job_id)
                );
            """)

    @contextlib.contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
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
        resumable: bool = False,
    ) -> tuple[Job, bool]:
        # Compare the actual request before assigning any randomized URL references.
        fingerprint = _fingerprint(kind, snapshot, parent_id, timeout)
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
            private = {}
            job = Job(
                job_id=uuid.uuid4().hex,
                trace_id=parent.trace_id if parent else uuid.uuid4().hex,
                parent_id=parent_id,
                type=kind,
                input=redact_urls(snapshot, private),
                fingerprint=fingerprint,
                idempotency_key=key,
                deadline=time.time() + timeout if timeout else None,
                timeout=timeout,
            )
            if private:
                job.private_urls = "resume" if resumable else "execution"
                atomic_write(self._url_file(job), json.dumps(private))
            try:
                db.execute(
                    "INSERT INTO jobs VALUES (?, ?, ?)", (job.job_id, key, job.model_dump_json())
                )
            except sqlite3.Error:
                if private:
                    self._url_file(job).unlink(missing_ok=True)
                raise
            return job, True

    def _url_file(self, job: Job) -> Path:
        return self.path.parent / "job-urls" / f"{uuid.UUID(job.job_id).hex}.json"

    def execution_input(self, job: Job) -> dict[str, Any]:
        """Return a transient copy for validation and dispatch. Never mutate the job."""
        if not job.private_urls:
            return job.input
        try:
            private = json.loads(self._url_file(job).read_bytes())
            snapshot = restore_urls(job.input, private)
            if _fingerprint(job.type, snapshot, job.parent_id, job.timeout) == job.fingerprint:
                return snapshot
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        raise ToolkitError("configuration", "Cannot restore protected job URLs", 3)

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
        with self.connection() as db:
            return self._get(db, job_id)

    def list(self, limit: int = 100) -> list[Job]:
        with self.connection() as db:
            return [
                Job.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT document FROM jobs ORDER BY rowid DESC LIMIT ?", (limit,)
                )
            ]

    def claim(self, job_id: str, attempt: int) -> bool:
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status != "running" or job.attempt != attempt:
                return False
            if job.runner and runner_alive(job.runner):
                return False
            job.runner = runner_identity()
            self._save(db, job)
            return True

    def finish(self, job_id: str, attempt: int, status: Status, **changes: Any) -> Job:
        if status not in TERMINAL:
            raise ValueError("finish requires a terminal state")
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status != "running" or job.attempt != attempt:
                return job
            job.status = status
            job.runner = None
            for name in ("result", "error"):
                if name in changes:
                    setattr(job, name, redact_urls(changes[name]))
            remove_urls = job.private_urls and (
                status == "completed" or job.private_urls == "execution"
            )
            if remove_urls:
                job.private_urls = None
            self._save(db, job)
        if remove_urls:
            with contextlib.suppress(OSError):
                self._url_file(job).unlink(missing_ok=True)
        return job

    def resume(self, job_id: str) -> tuple[Job, bool]:
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status not in {"failed", "cancelled", "unknown"}:
                return job, False
            if job.runner and runner_alive(job.runner):
                raise ToolkitError("busy", "Previous runner is still alive", 3)
            job.status = "running"
            job.attempt += 1
            job.runner = None
            job.error = None
            job.result = None
            job.deadline = time.time() + job.timeout if job.timeout else None
            return self._save(db, job), True

    def observe(
        self,
        job_id: str,
        attempt: int,
        kind: str,
        data: dict[str, Any],
        record_id: str | None = None,
    ) -> bool:
        with self.connection() as db:
            job = self._get(db, job_id)
            if job.status != "running" or job.attempt != attempt:
                return False
            cursor = db.execute(
                "INSERT OR IGNORE INTO observations VALUES (?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    record_id or uuid.uuid4().hex,
                    attempt,
                    kind,
                    json.dumps(redact_urls(data)),
                    time.time(),
                ),
            )
            return cursor.rowcount == 1

    def observations(self, job_id: str) -> list[dict[str, Any]]:
        with self.connection() as db:
            self._get(db, job_id)
            return [
                {
                    "record_id": r[0],
                    "attempt": r[1],
                    "record_type": r[2],
                    "data": json.loads(r[3]),
                    "created_at": r[4],
                }
                for r in db.execute(
                    "SELECT record_id, attempt, record_type, data, created_at FROM observations "
                    "WHERE job_id=? ORDER BY rowid",
                    (job_id,),
                )
            ]

    def dispatched(self, job: Job) -> bool:
        return any(
            r["attempt"] == job.attempt and r["record_type"] == "dispatch"
            for r in self.observations(job.job_id)
        )

    def reconcile(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status == "running" and job.runner and not runner_alive(job.runner):
            return self.finish(
                job_id,
                job.attempt,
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
                job.attempt,
                "unknown",
                error={
                    "code": "runner_lost",
                    "message": "No runner claimed this job",
                },
            )
        return job

    def record(self, job_id: str) -> dict[str, Any]:
        job = self.reconcile(job_id)
        # Also protect exports of jobs submitted by earlier toolkit versions.
        return redact_urls(
            {
                **job.model_dump(exclude={"fingerprint", "private_urls"}),
                "observations": self.observations(job_id),
            }
        )
