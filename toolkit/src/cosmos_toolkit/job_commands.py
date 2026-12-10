# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Recovery commands operate on facts without importing the original tool."""

from __future__ import annotations

import time
from typing import Any

import click

from .contracts import ToolkitError
from .runtime import Runtime


def commands() -> click.Group:
    from .cli import emit

    @click.group("jobs")
    def jobs() -> None:
        """List, inspect, wait or cancel a durable execution."""

    @jobs.command("list")
    @click.option("--limit", type=click.IntRange(1, 1000), default=100)
    @click.pass_obj
    def listing(runtime: Runtime, limit: int) -> None:
        emit(
            {
                "ok": True,
                "result": {
                    "jobs": [
                        runtime.jobstore.record(j.job_id) for j in runtime.jobstore.list(limit)
                    ]
                },
            }
        )

    def output(runtime: Runtime, job_id: str) -> dict[str, Any]:
        return runtime.jobstore.record(job_id)

    @jobs.command("get")
    @click.argument("job_id")
    @click.pass_obj
    def get(runtime: Runtime, job_id: str) -> None:
        emit({"ok": True, "result": output(runtime, job_id)})

    @jobs.command("wait")
    @click.argument("job_id")
    @click.option("--timeout", type=click.FloatRange(min=0), default=None)
    @click.pass_obj
    def wait(runtime: Runtime, job_id: str, timeout: float | None) -> None:
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            record = output(runtime, job_id)
            if record["status"] != "running":
                emit({"ok": True, "result": record})
                return
            if deadline is not None and time.monotonic() >= deadline:
                exc = ToolkitError("wait_timeout", "Stopped waiting; the job continues running", 4)
                exc.job = record
                raise exc
            time.sleep(0.1)

    @jobs.command("cancel")
    @click.argument("job_id")
    @click.option(
        "--force", is_flag=True, help="Record unknown without signalling an unreachable runner"
    )
    @click.pass_obj
    def cancelling(runtime: Runtime, job_id: str, force: bool) -> None:
        from .execution import cancel

        cancel(runtime, job_id, force=force)
        emit({"ok": True, "result": output(runtime, job_id)})

    return jobs
