# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One typed contract and execution path for every command."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from types import ModuleType

    from .runtime import Runtime

API_VERSION = 1


class ToolkitError(Exception):
    """An expected failure with a stable machine-readable code and process exit status."""

    def __init__(self, code: str, message: str, exit_code: int = 1):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VlmChat(Protocol):
    async def chat(self, **turn: Any) -> Any: ...


@dataclass(frozen=True)
class Context:
    runtime: Runtime

    @cached_property
    def vlm(self) -> VlmChat:
        """Get the configured VLM client for this invocation on first use."""
        from .discovery import resolve

        tool = resolve(self.runtime, "vlm")
        create_client = getattr(tool, "create_client", None)
        if not callable(create_client):
            raise ToolkitError("plugin_contract", "The vlm tool must provide create_client", 3)
        return create_client(self, self.runtime.settings(tool, {}))

    @property
    def media(self) -> ModuleType:
        from . import media

        return media


@dataclass(frozen=True)
class Action:
    Input: type[BaseModel]
    Output: type[BaseModel]
    run: Callable[[Context, Any, Any], Awaitable[BaseModel]]
    summary: str = ""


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

    async def execute(self, ctx: Context, inputs: Any, settings: Any) -> BaseModel:
        raise NotImplementedError

    def commands(self) -> dict[str, Action]:
        if self.actions:
            return dict(self.actions)
        return {"": Action(self.Input, self.Output, self.execute, self.summary)}
