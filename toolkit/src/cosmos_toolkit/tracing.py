# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Metadata-only retained traces, with an optional NeMo Relay export boundary."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from .jobs import Job

logger = logging.getLogger(__name__)
_ACTIVE_RELAY: ContextVar[Any] = ContextVar("cosmos_relay", default=None)


class Trace:
    def __init__(self, home: Path, job: Job):
        self.path = home / "traces" / f"{job.job_id}.jsonl"
        self.metadata = {
            "job_id": job.job_id,
            "parent_id": job.parent_id,
            "trace_id": job.trace_id,
            "attempt": job.attempt,
            "tool": job.type,
        }
        self.relay: Any = None
        self.handle: Any = None
        self.activation: Any = None
        self.token: Any = None

    def event(self, name: str, **safe: Any) -> None:
        # Values are supplied by the execution boundary, never raw plugin payloads.
        event = {**self.metadata, "event": name, "timestamp": time.time(), **safe}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            with os.fdopen(descriptor, "a") as stream:
                stream.write(json.dumps(event) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except Exception as exc:
            logger.warning("Local trace retention degraded (%s)", type(exc).__name__)
        if self.handle is not None:
            try:
                self.relay.scope.event(name, handle=self.handle, data=event)
            except Exception as exc:
                logger.warning("Relay observation export failed (%s)", type(exc).__name__)

    async def start(self) -> None:
        self.event("job_start")
        config = os.environ.get("COSMOS_RELAY_CONFIG")
        if not config:
            return
        try:
            if not Path(config).is_file():
                raise FileNotFoundError(config)
            import nemo_relay

            self.relay = nemo_relay
            if _ACTIVE_RELAY.get() is None:
                self.activation = nemo_relay.plugin.activate({}, config)
                await asyncio.wait_for(self.activation.__aenter__(), timeout=2)
                self.token = _ACTIVE_RELAY.set(nemo_relay)
            self.handle = nemo_relay.scope.push(
                self.metadata["tool"],
                nemo_relay.ScopeType.Tool,
                data=self.metadata,
                metadata=self.metadata,
            )
        except Exception as exc:
            logger.warning(
                "Relay tracing unavailable (%s); local traces retained", type(exc).__name__
            )

    async def end(self, status: str) -> None:
        self.event("job_end", status=status)
        try:
            if self.handle is not None:
                self.relay.scope.pop(self.handle, metadata={"status": status})
            if self.activation is not None:
                await asyncio.wait_for(self.relay.subscribers.flush_async(), timeout=1)
        except Exception as exc:
            logger.warning("Relay trace completion failed (%s)", type(exc).__name__)
        finally:
            if self.token is not None:
                _ACTIVE_RELAY.reset(self.token)
            if self.activation is not None:
                try:
                    await asyncio.wait_for(self.activation.__aexit__(None, None, None), timeout=1)
                except Exception as exc:
                    logger.warning("Relay shutdown failed (%s)", type(exc).__name__)
