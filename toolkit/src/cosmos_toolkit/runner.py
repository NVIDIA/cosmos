# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Private detached process entry point. It never resubmits or silently retries a job."""

from __future__ import annotations

import asyncio
import sys

from .discovery import resolve
from .execution import run_job
from .runtime import Runtime


def main() -> None:
    runtime = Runtime()
    job = runtime.jobstore.get(sys.argv[1])
    if not runtime.jobstore.claim(job.job_id, job.attempt):
        return
    try:
        tool = resolve(runtime, job.input["tool"])
        action = tool.commands()[job.input["action"]]
        asyncio.run(
            run_job(runtime, job, tool, action, resume="--resume" in sys.argv[2:], claimed=True)
        )
    except (Exception, SystemExit) as exc:
        runtime.jobstore.finish(
            job.job_id,
            job.attempt,
            "failed",
            error={
                "code": "runner_start",
                "message": f"Runner initialization failed ({type(exc).__name__})",
                "exit_code": 1,
            },
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
