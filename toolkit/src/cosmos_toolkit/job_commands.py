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
        """List, inspect, wait, cancel or explicitly resume a durable execution."""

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
    @click.pass_obj
    def cancelling(runtime: Runtime, job_id: str) -> None:
        from .execution import cancel

        cancel(runtime, job_id)
        emit({"ok": True, "result": output(runtime, job_id)})

    @jobs.command("resume")
    @click.argument("job_id")
    @click.pass_obj
    def resume(runtime: Runtime, job_id: str) -> None:
        from .discovery import resolve
        from .execution import action_signature, launch

        job = runtime.jobstore.get(job_id)
        tool = resolve(runtime, job.input["tool"])
        action_name = job.input["action"]
        action = tool.commands().get(action_name)
        if action is None:
            raise ToolkitError(
                "not_resumable", f"Saved action {action_name!r} is no longer registered", 2
            )
        if action.resume is None:
            raise ToolkitError(
                "not_resumable", "Atomic calls cannot resume; explicitly submit a new call", 2
            )
        if job.input.get("definition") != action_signature(action):
            raise ToolkitError("invalid_input", "Action definition changed since submission", 2)
        # Definition changes cannot accidentally run against an old input/settings schema.
        action.Input.model_validate(job.input["inputs"], by_name=True, by_alias=False)
        runtime.restore_settings(tool, job.input["settings"])
        job, resumed = runtime.jobstore.resume(job_id)
        if not resumed:
            raise ToolkitError("conflict", "Job is not in a resumable state", 3)
        launch(runtime, job, resume=True)
        emit({"ok": True, "result": output(runtime, job_id)})

    return jobs
