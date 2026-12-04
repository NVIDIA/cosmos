# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One typed contract and execution path for every command."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from types import ModuleType

    from .execution import Execution
    from .runtime import Runtime
    from .vlm import VlmClient

API_VERSION = 1


class ToolkitError(Exception):
    """An expected failure with a stable machine-readable code and process exit status."""

    def __init__(self, code: str, message: str, exit_code: int = 1, *, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code
        self.details = details


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Context:
    runtime: Runtime
    execution: Execution | None = None

    @property
    def job_id(self) -> str | None:
        return self.execution.job.job_id if self.execution else None

    @property
    def jobstore(self):
        return self.runtime.jobstore

    def observe(self, kind: str, data: dict[str, Any], record_id: str | None = None) -> bool:
        if not self.execution:
            raise RuntimeError("Observations require an execution")
        return self.execution.observe(kind, data, record_id)

    def backend_request(self, request_id: str | None = None) -> None:
        """Call BEFORE remote submission, then again as soon as its ID is known."""
        if not self.execution:
            raise RuntimeError("Backend requests require an execution")
        self.execution.dispatch(request_id)

    def cancellation_confirmed(self) -> None:
        """Only call after the backend confirms it stopped the request."""
        if self.execution:
            self.execution.confirm_cancel()

    @property
    def media(self) -> ModuleType:
        from . import media

        return media

    @cached_property
    def video(self) -> ModuleType:
        """The optional video plugin's local processing functions."""
        from .discovery import resolve

        try:
            tool = resolve(self.runtime, "video")
        except ToolkitError as exc:
            if exc.code == "not_found":
                raise ToolkitError(
                    "configuration", "Install the video plugin to use ctx.video", 3
                ) from exc
            raise
        provider = getattr(tool, "processing", None)
        if not all(
            callable(getattr(provider, name, None))
            for name in ("probe", "clip", "chunk", "sample_frames")
        ):
            raise ToolkitError(
                "plugin_contract", "The video tool does not provide local video processing", 3
            )
        return provider

    @cached_property
    def vlm(self) -> VlmClient:
        """The configured model client, shared within this invocation."""
        from .vlm import VLM_TOOL, VlmClient

        return VlmClient(
            lambda: self.runtime.settings(VLM_TOOL, {}),
            before_request=self.backend_request if self.execution else None,
        )


@dataclass(frozen=True)
class Action:
    Input: type[BaseModel]
    Output: type[BaseModel]
    run: Callable[[Context, Any, Any], Awaitable[BaseModel]]
    summary: str = ""
    resume: Callable[[Context, Any, Any], Awaitable[BaseModel]] | None = None


class Tool:
    """Declare one command, or named actions sharing Settings.

    Classes and instances can be registered. Constructors must accept no arguments.
    ``settings_from_config=False`` keeps recovery commands independent of tool settings.
    """

    api_version: ClassVar[int] = API_VERSION
    name: ClassVar[str]
    summary: ClassVar[str]
    Settings: ClassVar[type[BaseModel]] = Empty
    Input: ClassVar[type[BaseModel]] = Empty
    Output: ClassVar[type[BaseModel]] = Empty
    actions: ClassVar[Mapping[str, Action]] = {}
    settings_from_config: ClassVar[bool] = True
    local_only: ClassVar[bool] = False
    # Opt in when every remote submission is explicitly recorded through the context.
    reports_backend_requests: ClassVar[bool] = False
    default_timeout: ClassVar[float] = 600

    async def check(self, ctx: Context, settings: Any) -> dict[str, Any]:
        return {"capabilities": {}, "blockers": []}

    async def probe(self, ctx: Context, settings: Any) -> dict[str, Any]:
        raise ToolkitError("probe_unavailable", "This tool has no end-to-end probe", 3)

    async def execute(self, ctx: Context, inputs: Any, settings: Any) -> BaseModel:
        raise NotImplementedError

    def commands(self) -> dict[str, Action]:
        if self.actions:
            return dict(self.actions)
        return {"": Action(self.Input, self.Output, self.execute, self.summary)}
