# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Optional, metadata-only exporter hook. Core owns no telemetry files or SDK."""

from __future__ import annotations

import atexit
import logging
import queue
import threading
import time
from importlib import metadata
from typing import Any

from .jobs import Job

logger = logging.getLogger(__name__)
_queue: queue.Queue = queue.Queue(maxsize=1024)
_instances: dict[str, Any] = {}
_lock = threading.Lock()
_thread: threading.Thread | None = None


def _work() -> None:
    while True:
        entries, event, barrier = _queue.get()
        try:
            if barrier is not None:
                for key, exporter in list(_instances.items()):
                    if exporter is not None:
                        try:
                            getattr(exporter, "close" if event else "flush", lambda: None)()
                            if event:
                                _instances[key] = None
                        except Exception as exc:
                            logger.warning("Trace exporter flush failed (%s)", type(exc).__name__)
                barrier.set()
                continue
            for entry in entries:
                key = entry.name + ":" + entry.value
                try:
                    if key not in _instances:
                        _instances[key] = None  # A broken import logs once per process.
                        _instances[key] = entry.load()()
                    exporter = _instances[key]
                    if exporter is not None:
                        exporter.export(dict(event))
                except Exception as exc:
                    logger.warning("Trace exporter failed (%s)", type(exc).__name__)
        finally:
            _queue.task_done()


def flush_exporters(timeout: float = 1, *, close: bool = False) -> bool:
    """Bound process-exit flushing; a slow exporter never owns the caller's deadline."""
    if _thread is None:
        return True
    barrier = threading.Event()
    try:
        _queue.put_nowait(((), close, barrier))
    except queue.Full:
        return False
    flushed = barrier.wait(timeout)
    if not flushed:
        logger.warning("Trace exporter flush timed out; telemetry may be incomplete")
    return flushed


atexit.register(flush_exporters, close=True)


class Trace:
    def __init__(self, home, job: Job):
        try:
            self.entries = tuple(metadata.entry_points(group="cosmos_toolkit.exporters"))
        except Exception as exc:
            logger.warning("Trace exporter discovery failed (%s)", type(exc).__name__)
            self.entries = ()
        self.metadata = {
            "job_id": job.job_id,
            "parent_id": job.parent_id,
            "trace_id": job.trace_id,
            "tool": job.type,
        }

    def event(self, name: str, **safe: Any) -> None:
        if not self.entries:
            return
        global _thread
        with _lock:
            if _thread is None:
                _thread = threading.Thread(target=_work, name="cosmos-exporters", daemon=True)
                _thread.start()
        if "record_type" in safe and safe["record_type"] not in {
            "dispatch",
            "backend_request",
            "progress",
            "model_request",
            "tool_call",
        }:
            safe["record_type"] = "custom"
        event = {**self.metadata, "event": name, "timestamp": time.time(), **safe}
        try:
            _queue.put_nowait((self.entries, event, None))
        except queue.Full:
            logger.warning("Trace exporter queue full; metadata event dropped")

    async def start(self) -> None:
        self.event("job_start")

    async def end(self, status: str) -> None:
        self.event("job_end", status=status)
