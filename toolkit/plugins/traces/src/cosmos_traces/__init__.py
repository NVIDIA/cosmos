# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Relay lifecycle exporter. Called serially on the core's daemon export worker."""

from __future__ import annotations

import asyncio
import contextvars
import os
from pathlib import Path


class RelayExporter:
    def __init__(self):
        import nemo_relay

        config = os.environ.get("COSMOS_RELAY_CONFIG")
        if not config or not Path(config).is_file():
            raise ValueError("Set COSMOS_RELAY_CONFIG to a Relay plugin configuration file")
        self.relay = nemo_relay
        self.runner = asyncio.Runner()
        self.activation = nemo_relay.plugin.activate({}, config)
        self.runner.run(self.activation.__aenter__())
        self.contexts = {}
        self.handles = {}

    def export(self, event):
        job_id = event["job_id"]
        if event["event"] == "job_start":
            context = contextvars.Context()

            async def start():
                self.handles[job_id] = self.relay.scope.push(
                    event["tool"],
                    self.relay.ScopeType.Tool,
                    handle=self.handles.get(event["parent_id"]),
                    data=event,
                    metadata=event,
                )

            self.runner.run(start(), context=context)
            self.contexts[job_id] = context
        elif job_id in self.handles:

            async def emit():
                handle = self.handles[job_id]
                if event["event"] == "job_end":
                    self.relay.scope.pop(handle, metadata={"status": event["status"]})
                    self.handles.pop(job_id)
                else:
                    self.relay.scope.event(event["event"], handle=handle, data=event)

            self.runner.run(emit(), context=self.contexts[job_id])
            if event["event"] == "job_end":
                self.contexts.pop(job_id)

    def flush(self):
        self.runner.run(self.relay.subscribers.flush_async())

    def close(self):
        try:
            self.flush()
            self.runner.run(self.activation.__aexit__(None, None, None))
        finally:
            self.runner.close()
