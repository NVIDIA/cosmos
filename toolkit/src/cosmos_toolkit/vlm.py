# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The shared single-turn chat client and its built-in tool."""

from collections.abc import Callable
from functools import cached_property
from typing import Any

import httpx
from pydantic import Field, HttpUrl, SecretStr, ValidationError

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


def _backend_error(response: httpx.Response, key: str) -> ToolkitError:
    try:
        body = response.json()
    except ValueError:
        body = None
    report = body.get("error", body) if isinstance(body, dict) else None
    reason = ""
    if isinstance(report, dict):
        reason = str(report.get("code", ""))
        report = report.get("message") or report.get("detail")
    message = report if isinstance(report, str) else ""
    normalized = (reason + " " + message).lower().replace("_", "").replace(" ", "")
    capacity = (
        response.status_code in {413, 429, 503}
        or "outofmemory" in normalized
        or reason.strip().lower() == "oom"
        or message.strip().lower() == "oom"
    )
    details: dict[str, Any] = {"status": response.status_code}
    if message:
        details["message"] = (message.replace(key, "[REDACTED]") if key else message)[:512]
    return ToolkitError(
        "capacity" if capacity else "backend_error",
        f"Model returned HTTP {response.status_code}",
        7 if capacity else 6,
        details=details,
    )


class VlmClient:
    def __init__(self, settings: VlmSettings | Callable[[], VlmSettings]):
        self._default_settings = settings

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
            raise _backend_error(response, key)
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
    name = "vlm"
    summary = "Send a single chat turn to a model endpoint"
    Input = ChatInput
    Output = ChatOutput
    Settings = VlmSettings

    async def execute(self, ctx: Context, inputs: ChatInput, settings: VlmSettings) -> ChatOutput:
        return await ctx.vlm.chat(**inputs.model_dump(), settings=settings)


VLM_TOOL = Vlm()
