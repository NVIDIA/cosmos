# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The shared single-turn chat client and its built-in tool."""

from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, HttpUrl, PositiveInt, SecretStr, ValidationError

from . import media, video_processing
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
    sample_locally: bool = Field(False, description="Send timestamped frames from a local video")
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tools: list[FunctionTool] = Field(default_factory=list)


class Effective(Empty):
    sent_frame_indices: list[int] | None = None
    sent_timestamps: list[float] | None = None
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
    capacity = response.status_code in {413, 429, 503} or "outofmemory" in normalized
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
    def __init__(self, settings: VlmSettings):
        self.settings = settings

    async def chat(self, **inputs: Any) -> ChatOutput:
        try:
            turn = ChatInput.model_validate(inputs)
        except ValidationError:
            raise ToolkitError("invalid_input", "Invalid chat input", 2) from None
        if turn.fps is not None and turn.video is None:
            raise ToolkitError("invalid_input", "Sampling FPS requires a video", 2)
        settings = self.settings
        content = []
        if turn.image:
            content.append(
                {"type": "image_url", "image_url": {"url": media.resolve(turn.image, "image")}}
            )
        indices: list[int] = []
        timestamps: list[float] = []
        if turn.sample_locally:
            if not turn.video or turn.fps is None or "://" in turn.video:
                raise ToolkitError(
                    "invalid_input", "Local frame sampling requires a local video and FPS", 2
                )
            sent_bytes = 0
            for frame in video_processing.sample_frames(Path(turn.video).expanduser(), turn.fps):
                sent_bytes += len(frame.jpeg)
                if sent_bytes > media.MAX_INLINE_BYTES:
                    raise ToolkitError(
                        "invalid_input", "Sampled frames exceed 64 MiB. Reduce FPS.", 2
                    )
                indices.append(frame.index)
                timestamps.append(frame.seconds)
                content.extend(
                    [
                        {"type": "text", "text": f"Frame {frame.index} at {frame.seconds:.6f} s"},
                        {
                            "type": "image_url",
                            "image_url": {"url": media.data_url("image/jpeg", frame.jpeg)},
                        },
                    ]
                )
            if not indices:
                raise ToolkitError("invalid_input", "No video frames could be sampled", 2)
        elif turn.video:
            block = {"type": "video_url", "video_url": {"url": media.resolve(turn.video, "video")}}
            if turn.fps and settings.backend == "openai":
                block["fps"] = turn.fps
            content.append(block)
        if turn.prompt:
            content.append({"type": "text", "text": turn.prompt})
        history = list(turn.messages)
        if content:
            history.append({"role": "user", "content": content})
        if not history:
            raise ToolkitError("invalid_input", "Supply a prompt, media or chat messages", 2)
        body = {"model": settings.model, "messages": history}
        if turn.tools:
            body["tools"] = [tool.model_dump(exclude_none=True) for tool in turn.tools]
        if turn.fps and not turn.sample_locally and settings.backend != "openai":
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
                    **observed,
                    not_reported=[k for k, v in observed.items() if v is None],
                    sent_frame_indices=indices or None,
                    sent_timestamps=timestamps or None,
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
        return await VlmClient(settings).chat(**inputs.model_dump())


VLM_TOOL = Vlm()
