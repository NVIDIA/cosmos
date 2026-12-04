# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The shared single-turn chat client and its built-in tool."""

from collections.abc import Callable
from functools import cached_property
from typing import Any

import httpx
from pydantic import Field, HttpUrl, SecretStr, ValidationError

from .backend_errors import backend_error
from .contracts import Context, Empty, Tool, ToolkitError


class VlmSettings(Empty):
    endpoint: HttpUrl
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    timeout: float = Field(120, gt=0, allow_inf_nan=False, description="HTTP timeout in seconds")


class ChatInput(Empty):
    prompt: str | None = Field(None, min_length=1)
    messages: list[dict[str, Any]] = Field(default_factory=list)


class Effective(Empty):
    """Observed details of a VLM call, including which values the backend did not report."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    not_reported: list[str] = Field(default_factory=list)


class ChatOutput(Empty):
    answer: str
    effective: Effective


class VlmClient:
    def __init__(
        self,
        settings: VlmSettings | Callable[[], VlmSettings],
        *,
        before_request: Callable[[], None] | None = None,
    ):
        self._default_settings = settings
        self._before_request = before_request

    @cached_property
    def settings(self) -> VlmSettings:
        """Resolve the context defaults only when a call needs them."""
        defaults = self._default_settings
        return defaults() if callable(defaults) else defaults

    async def chat(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict] | None = None,
        settings: VlmSettings | None = None,
    ) -> ChatOutput:
        try:
            turn = ChatInput(prompt=prompt, messages=messages if messages is not None else [])
        except ValidationError:
            raise ToolkitError("invalid_input", "Invalid chat prompt or messages", 2) from None
        history = list(turn.messages)
        if turn.prompt:
            history.append({"role": "user", "content": [{"type": "text", "text": turn.prompt}]})
        if not history:
            raise ToolkitError("invalid_input", "Supply a prompt or chat messages", 2)
        if settings is None:
            settings = self.settings
        key = settings.api_key.get_secret_value() if settings.api_key else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(timeout=settings.timeout) as client:
            try:
                if self._before_request is not None:
                    self._before_request()
                response = await client.post(
                    str(settings.endpoint),
                    headers=headers,
                    json={"model": settings.model, "messages": history},
                )
            except httpx.TimeoutException:
                raise ToolkitError("timeout", "Model request timed out", 9) from None
            except (httpx.ConnectError, httpx.ProxyError):
                raise ToolkitError(
                    "unreachable", "Could not connect to the model endpoint", 4
                ) from None
            except httpx.RequestError:
                raise ToolkitError(
                    "backend_error", "Model request failed during transport", 6
                ) from None
        if not response.is_success:
            raise backend_error(response, key)
        try:
            data = response.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            observed = {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "finish_reason": choice.get("finish_reason"),
            }
            return ChatOutput(
                answer=choice["message"]["content"],
                effective=Effective(
                    **observed, not_reported=[k for k, v in observed.items() if v is None]
                ),
            )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise ToolkitError(
                "backend_error",
                "Invalid chat completion response",
                6,
                details={"status": response.status_code},
            ) from None


class Vlm(Tool):
    reports_backend_requests = True
    name = "vlm"
    summary = "Send a single chat turn to a model endpoint"
    Input = ChatInput
    Output = ChatOutput
    Settings = VlmSettings

    async def execute(self, ctx: Context, inputs: ChatInput, settings: VlmSettings) -> ChatOutput:
        return await ctx.vlm.chat(**inputs.model_dump(), settings=settings)


VLM_TOOL = Vlm()
