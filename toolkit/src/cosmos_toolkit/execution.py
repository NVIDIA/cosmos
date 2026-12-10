# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Durable action execution and detached runners shared by all transports."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import signal
import subprocess
import sys
import time
from contextvars import ContextVar
from dataclasses import dataclass
from subprocess import Popen as spawn_runner
from typing import Any

from .contracts import Action, Context, Tool, ToolkitError
from .jobs import Job, JobStore
from .runtime import Runtime
from .tracing import Trace

CURRENT_JOB: ContextVar[Job | None] = ContextVar("cosmos_job", default=None)
LAST_JOB: ContextVar[dict[str, Any] | None] = ContextVar("cosmos_last_job", default=None)


def action_signature(action: Action) -> str:
    """Bind recovery to the submitted implementation and schemas, not a changed plugin."""
    function = action.run
    try:
        implementation = inspect.getsource(inspect.getmodule(function))
    except (OSError, TypeError):
        implementation = repr(function.__code__.co_code)
    value = [implementation, action.Input.model_json_schema(), action.Output.model_json_schema()]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass
class Execution:
    store: JobStore
    job: Job
    trace: Trace
    cancel_confirmed: bool = False

    def observe(self, kind: str, data: dict[str, Any], record_id: str | None = None) -> bool:
        from .dispatch import public

        written = self.store.observe(self.job.job_id, kind, public(data), record_id)
        if written:
            self.trace.event("observation")  # Arbitrary observation content is never telemetry.
        return written

    def dispatch(self, backend_request_id: str | None = None) -> None:
        self.observe("dispatch", {}, "dispatch")
        if self.store.get(self.job.job_id).status != "running":
            raise ToolkitError("cancelled", "Job stopped before backend dispatch", 130)
        if backend_request_id:
            self.observe("backend_request", {"backend_request_id": backend_request_id})

    def confirm_cancel(self) -> None:
        self.cancel_confirmed = True


async def run_job(
    runtime: Runtime,
    job: Job,
    tool: Tool,
    action: Action,
    *,
    claimed: bool = False,
) -> Job:
    from .dispatch import public

    store = runtime.jobstore
    if not claimed and not store.set_runner(job.job_id):
        return store.get(job.job_id)
    job = store.get(job.job_id)
    trace = Trace(runtime.home, job)
    execution = Execution(store, job, trace)
    outermost = CURRENT_JOB.get() is None
    token = CURRENT_JOB.set(job)
    # Replace SIGTERM only in a real main-thread event loop; restore before returning.
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    previous = signal.getsignal(signal.SIGTERM)
    installed = False
    try:
        if outermost:
            loop.add_signal_handler(signal.SIGTERM, task.cancel)
            installed = True
    except (RuntimeError, ValueError, NotImplementedError):
        pass
    try:
        await trace.start()
        if job.input.get("definition") != action_signature(action):
            raise ToolkitError("invalid_input", "Action definition changed since submission", 2)
        parsed = action.Input.model_validate(job.input["inputs"], by_name=True, by_alias=False)
        # Environment/config changes never change a submitted call's effective settings.
        settings = runtime.restore_settings(tool, job.input["settings"])
        function = action.run
        remaining = job.deadline - time.time() if job.deadline else None
        if remaining is not None and remaining <= 0:
            raise TimeoutError
        if not tool.local_only:
            # Existing third-party tools may submit remotely without emitting a request ID.
            # Conservatively persist intent before entering their code.
            execution.dispatch()
        async with asyncio.timeout(remaining):
            with contextlib.redirect_stdout(sys.stderr):
                output = await function(Context(runtime, execution), parsed, settings)
        if not isinstance(output, action.Output):
            raise ToolkitError("output_contract", "Tool did not return its declared Output model")
        output = action.Output.model_validate(
            output.model_dump(mode="python"), by_name=True, by_alias=False
        )
        result = public(output)
        job = store.finish(job.job_id, "completed", result=result)
    except (asyncio.CancelledError, KeyboardInterrupt, TimeoutError) as exc:
        uncertain = store.dispatched(job) and not execution.cancel_confirmed
        timeout = isinstance(exc, TimeoutError)
        status = "unknown" if uncertain else "failed" if timeout else "cancelled"
        job = store.finish(
            job.job_id,
            status,
            error={
                "code": "timeout" if timeout else "cancelled",
                "message": "Backend outcome uncertain" if uncertain else "Execution stopped",
                "exit_code": 9 if timeout else 130,
            },
        )
    except (Exception, SystemExit) as exc:
        code = exc.code if isinstance(exc, ToolkitError) else "execution"
        message = (
            str(exc)
            if isinstance(exc, ToolkitError)
            else f"Tool execution failed ({type(exc).__name__})"
        )
        job = store.finish(
            job.job_id,
            "unknown" if not isinstance(exc, ToolkitError) and store.dispatched(job) else "failed",
            error={
                "code": code,
                "message": message,
                "exit_code": exc.exit_code if isinstance(exc, ToolkitError) else 1,
            },
        )
    finally:
        await trace.end(store.get(job.job_id).status)
        CURRENT_JOB.reset(token)
        if installed:
            loop.remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGTERM, previous)
    return job


def launch(runtime: Runtime, job: Job) -> Job:
    """Child receives only a job ID. Secrets and user payloads never enter argv."""
    env = {**os.environ, "COSMOS_HOME": str(runtime.home.resolve())}
    if runtime.catalog_override:
        env["COSMOS_CATALOG"] = runtime.catalog_override
    try:
        runtime.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(
            runtime.home / "runner.log", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600
        )
        with os.fdopen(descriptor, "ab") as log:
            argv = [sys.executable, "-m", "cosmos_toolkit.runner", job.job_id]
            process = spawn_runner(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                close_fds=True,
            )
        # Wait for ownership acknowledgement, not execution. Detect import/startup failures.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            latest = runtime.jobstore.get(job.job_id)
            if latest.runner or latest.status != "running":
                return latest
            if process.poll() is not None:
                break
            time.sleep(0.02)
        if process.poll() is None:
            process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1)
        latest = runtime.jobstore.get(job.job_id)
        uncertain = runtime.jobstore.dispatched(latest)
        Trace(runtime.home, latest).event(
            "runner_start_failed", status="unknown" if uncertain else "failed"
        )
        return runtime.jobstore.finish(
            job.job_id,
            "unknown" if uncertain else "failed",
            error={
                "code": "runner_start",
                "message": "Detached runner did not acknowledge startup",
                "exit_code": 1,
            },
        )
    except OSError as exc:
        Trace(runtime.home, job).event("runner_start_failed", status="failed")
        return runtime.jobstore.finish(
            job.job_id,
            "failed",
            error={
                "code": "runner_start",
                "message": f"Cannot launch runner ({type(exc).__name__})",
                "exit_code": 1,
            },
        )


def cancel(runtime: Runtime, job_id: str, *, force: bool = False) -> Job:
    return runtime.jobstore.cancel(job_id, force=force)
