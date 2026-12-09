# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The shared single-turn chat client and its built-in tool."""

from collections.abc import Callable
from functools import cached_property
from typing import Any, Literal

import httpx
from pydantic import Field, HttpUrl, PositiveInt, SecretStr, ValidationError

from . import media
from .backend_errors import backend_error
from .contracts import Context, Empty, Tool, ToolkitError


class VlmSettings(Empty):
    endpoint: HttpUrl
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    backend: Literal["openai", "vllm", "cosmos_reason_nim"] = "openai"
    timeout: float = Field(120, gt=0, allow_inf_nan=False, description="HTTP timeout in seconds")


class ChatInput(Empty):
    prompt: str | None = Field(None, min_length=1)
    image: str | None = Field(None, min_length=1, description="Local image path or HTTP(S) URL")
    video: str | None = Field(None, min_length=1, description="Local video path or HTTP(S) URL")
    fps: PositiveInt | None = Field(None, description="Requested video sampling rate in frames/s")
    messages: list[dict[str, Any]] = Field(default_factory=list)


class Effective(Empty):
    """Observed details of a VLM call, including which values the backend did not report."""

    frame_count: int | None = None
    fps: float | None = None
    timestamps: list[float] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    not_reported: list[str] = Field(default_factory=list)


class ChatOutput(Empty):
    answer: str
    requested_fps: int | None = None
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
        **inputs: Any,
    ) -> ChatOutput:
        try:
            turn = ChatInput(
                prompt=prompt, messages=messages if messages is not None else [], **inputs
            )
        except ValidationError:
            raise ToolkitError("invalid_input", "Invalid chat input", 2) from None
        if turn.fps is not None and turn.video is None:
            raise ToolkitError("invalid_input", "Sampling FPS requires a video", 2)
        if not (turn.messages or turn.prompt or turn.image or turn.video):
            raise ToolkitError("invalid_input", "Supply a prompt, media or chat messages", 2)
        if settings is None:
            settings = self.settings
        budget = media.InlineBudget()
        content = []
        if turn.fps is not None and settings.backend == "openai":
            raise ToolkitError(
                "invalid_input",
                "For server-side --fps, select --backend vllm or --backend cosmos_reason_nim.",
                2,
            )
        for kind, source in (("image", turn.image), ("video", turn.video)):
            if source:
                tag = f"{kind}_url"
                content.append({"type": tag, tag: {"url": media.resolve(source, kind, budget)}})
        if turn.prompt:
            content.append({"type": "text", "text": turn.prompt})
        history = list(turn.messages)
        if content:
            history.append({"role": "user", "content": content})
        body = {"model": settings.model, "messages": history}
        if turn.fps is not None:
            body["media_io_kwargs"] = {"video": {"fps": turn.fps}}
        key = settings.api_key.get_secret_value() if settings.api_key else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(timeout=settings.timeout) as client:
            try:
                if self._before_request is not None:
                    self._before_request()
                response = await client.post(
                    str(settings.endpoint),
                    headers=headers,
                    json=body,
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
            sampling = data.get("effective") or {}
            observed = {
                "frame_count": sampling.get("frame_count"),
                "fps": sampling.get("fps"),
                "timestamps": sampling.get("timestamps"),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "finish_reason": choice.get("finish_reason"),
            }
            return ChatOutput(
                answer=choice["message"]["content"],
                requested_fps=turn.fps,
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
