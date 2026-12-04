# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The shared single-turn chat client and its built-in tool."""

from collections.abc import Callable
from copy import deepcopy
from functools import cached_property
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, HttpUrl, PositiveInt, SecretStr, ValidationError

from . import media
from .contracts import Context, Empty, Tool, ToolkitError


class VlmSettings(Empty):
    endpoint: HttpUrl
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    backend: Literal["openai", "vllm", "cosmos_reason_nim"] = "openai"
    timeout: float = Field(120, gt=0, allow_inf_nan=False, description="HTTP timeout in seconds")


class FunctionSpec(Empty):
    name: str = Field(min_length=1)
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class FunctionTool(Empty):
    type: Literal["function"] = "function"
    function: FunctionSpec


class ChatInput(Empty):
    prompt: str | None = Field(None, min_length=1)
    image: str | None = Field(None, min_length=1, description="Local image path or HTTP(S) URL")
    video: str | None = Field(None, min_length=1, description="Local video path or HTTP(S) URL")
    fps: PositiveInt | None = Field(None, description="Requested video sampling rate in frames/s")
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tools: list[FunctionTool] = Field(default_factory=list)

    def history(self):
        history = [deepcopy(message) for message in self.messages]
        content = []
        for kind, source in (("image", self.image), ("video", self.video)):
            if source:
                if media.scheme(source) not in ("", "http", "https", "data"):
                    raise ToolkitError("invalid_input", "Expected a local path or HTTP(S) URL", 2)
                tag = f"{kind}_url"
                content.append({"type": tag, tag: {"url": source}})
        if self.prompt:
            content.append({"type": "text", "text": self.prompt})
        if content:
            history.append({"role": "user", "content": content})
        if not history:
            raise ToolkitError("invalid_input", "Supply a prompt, media or chat messages", 2)
        return history


class Effective(Empty):
    """Observed details of a VLM call, including which values the backend did not report."""

    frame_count: int | None = None
    fps: float | None = None
    timestamps: list[float] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    not_reported: list[str] = Field(default_factory=list)


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"]
    function: FunctionCall


class Reply(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class ChatOutput(Empty):
    answer: str | None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    requested_fps: int | None = None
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


def user_media(history, budget):
    for message in history:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for index, block in enumerate(content):
            tag = block.get("type") if isinstance(block, dict) else None
            if tag not in ("image_url", "video_url") or not isinstance(block.get(tag), dict):
                continue
            url = block[tag].get("url")
            if isinstance(url, str):
                if url[:5].lower() == "data:":
                    budget.count_data_url(url)
                if message.get("role") == "user":
                    yield content, index, tag, url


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
        **inputs: Any,
    ) -> ChatOutput:
        try:
            turn = ChatInput(
                prompt=prompt, messages=messages if messages is not None else [], **inputs
            )
        except ValidationError:
            raise ToolkitError("invalid_input", "Invalid chat input", 2) from None
        history = turn.history()
        budget = media.InlineBudget()
        parts = list(user_media(history, budget))
        if turn.fps is not None and not any(tag == "video_url" for _, _, tag, _ in parts):
            raise ToolkitError("invalid_input", "Sampling FPS requires a video", 2)
        if settings is None:
            settings = self.settings
        if turn.fps is not None and settings.backend == "openai":
            raise ToolkitError(
                "invalid_input",
                "For server-side --fps, select --backend vllm or --backend cosmos_reason_nim.",
                2,
            )
        for blocks, index, tag, url in parts:
            if not media.scheme(url):
                blocks[index][tag]["url"] = media.resolve(url, tag.removesuffix("_url"), budget)
        body = {"model": settings.model, "messages": history}
        if turn.tools:
            body["tools"] = [tool.model_dump(exclude_none=True) for tool in turn.tools]
        if turn.fps is not None:
            body["media_io_kwargs"] = {"video": {"fps": turn.fps}}
        key = settings.api_key.get_secret_value() if settings.api_key else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(timeout=settings.timeout) as client:
            try:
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
            raise _backend_error(response, key)
        try:
            data = response.json()
            choice = data["choices"][0]
            message = Reply.model_validate(choice["message"])
            if message.content is None and not message.tool_calls:
                raise ValueError("Empty reply")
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
                answer=message.content,
                tool_calls=message.tool_calls or [],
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
    name = "vlm"
    summary = "Send a single chat turn to a model endpoint"
    Input = ChatInput
    Output = ChatOutput
    Settings = VlmSettings

    async def execute(self, ctx: Context, inputs: ChatInput, settings: VlmSettings) -> ChatOutput:
        return await ctx.vlm.chat(**inputs.model_dump(), settings=settings)


VLM_TOOL = Vlm()
