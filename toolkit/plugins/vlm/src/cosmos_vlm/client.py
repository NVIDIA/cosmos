# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Single-turn, OpenAI-compatible VLM transport."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Self

import httpx
from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    PositiveInt,
    SecretStr,
    ValidationError,
    model_validator,
)

from cosmos_toolkit import Empty, ToolkitError, video_processing
from cosmos_toolkit.media import data_url


class Settings(Empty):
    endpoint: HttpUrl
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    backend: Literal["openai", "vllm", "cosmos_reason_nim"] = "openai"


class FunctionSpec(Empty):
    name: str = Field(min_length=1)
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class FunctionTool(Empty):
    type: Literal["function"] = "function"
    function: FunctionSpec


class Input(Empty):
    prompt: str | None = Field(None, min_length=1)
    image: str | None = Field(None, min_length=1, description="Local image path or HTTP(S) URL")
    video: str | None = Field(None, min_length=1, description="Local video path or HTTP(S) URL")
    fps: PositiveInt | None = Field(None, description="Requested video sampling rate in frames/s")
    sample_locally: bool = Field(False, description="Send timestamped frames from a local video")
    messages: list[dict[str, Any]] = Field(
        default_factory=list, description="Prior or complete chat messages in wire format"
    )
    tools: list[FunctionTool] = Field(
        default_factory=list, description="Functions available to the caller"
    )

    @model_validator(mode="after")
    def validate_turn(self) -> Self:
        if not (self.prompt or self.image or self.video or self.messages):
            raise ValueError("Supply a prompt, media or chat messages")
        if self.fps is not None and not self.video:
            raise ValueError("Sampling FPS requires a video")
        if self.sample_locally and (not self.video or self.fps is None or "://" in self.video):
            raise ValueError("Client sampling requires a local video and a sampling FPS")
        return self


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


class Effective(Empty):
    frame_count: int | None = None
    fps: float | None = None
    timestamps: list[float] | None = Field(None, description="Backend sample times in seconds")
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    not_reported: list[str] = Field(default_factory=list)
    sent_frame_indices: list[int] | None = None
    sent_timestamps: list[float] | None = Field(None, description="Client frame times in seconds")


class Output(Empty):
    answer: str | None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    requested_fps: int | None
    effective: Effective


MediaResolver = Callable[[str, Literal["image", "video"]], str]


def _request(
    resolve_media: MediaResolver, inputs: Input, settings: Settings
) -> tuple[dict, list[int], list[float]]:
    content = []
    indices, timestamps = [], []
    if inputs.image:
        content.append(
            {"type": "image_url", "image_url": {"url": resolve_media(inputs.image, "image")}}
        )
    if inputs.video:
        if inputs.sample_locally:
            for frame in video_processing.sample_frames(
                Path(inputs.video).expanduser(), inputs.fps
            ):
                indices.append(frame.index)
                timestamps.append(frame.seconds)
                content.extend(
                    [
                        {"type": "text", "text": f"Frame {frame.index} at {frame.seconds:.6f} s"},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url("image/jpeg", frame.jpeg)},
                        },
                    ]
                )
            if not indices:
                raise ToolkitError("invalid_input", "No video frames could be sampled", 2)
        else:
            block = {
                "type": "video_url",
                "video_url": {"url": resolve_media(inputs.video, "video")},
            }
            if inputs.fps and settings.backend == "openai":
                block["fps"] = inputs.fps
            content.append(block)
    if inputs.prompt:
        content.append({"type": "text", "text": inputs.prompt})
    messages = list(inputs.messages)
    if content:
        messages.append({"role": "user", "content": content})
    body = {"model": settings.model, "messages": messages}
    if inputs.tools:
        body["tools"] = [tool.model_dump(exclude_none=True) for tool in inputs.tools]
    if inputs.fps and not inputs.sample_locally and settings.backend != "openai":
        body["media_io_kwargs"] = {"video": {"fps": inputs.fps}}
    return body, indices, timestamps


class VlmClient:
    """Send chat turns using one tool invocation's media context and VLM settings."""

    def __init__(self, resolve_media: MediaResolver, settings: Settings):
        self._resolve_media = resolve_media
        self._settings = settings

    async def chat(self, **turn: Any) -> Output:
        try:
            inputs = Input.model_validate(turn)
        except ValidationError as exc:
            fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors() if e["loc"])
            raise ToolkitError(
                "invalid_input", f"Invalid VLM input: {fields or 'chat turn'}", 2
            ) from exc
        settings = self._settings
        body, indices, timestamps = _request(self._resolve_media, inputs, settings)
        headers = {}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key.get_secret_value()}"
        async with httpx.AsyncClient(timeout=120) as client:
            try:
                response = await client.post(str(settings.endpoint), headers=headers, json=body)
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ToolkitError(
                    "backend", f"Model returned HTTP {exc.response.status_code}"
                ) from exc
            except httpx.RequestError as exc:
                raise ToolkitError("unreachable", "Could not reach the model endpoint", 4) from exc
        try:
            data = response.json()
            choice = data["choices"][0]
            message = Reply.model_validate(choice["message"])
            if message.content is None and not message.tool_calls:
                raise ValueError("Missing reply")
            usage = data.get("usage") or {}
            observed = data.get("effective") or {}
            reported = {
                "frame_count": observed.get("frame_count"),
                "fps": observed.get("fps"),
                "timestamps": observed.get("timestamps"),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "finish_reason": choice.get("finish_reason"),
            }
            effective = Effective(
                **reported,
                not_reported=[k for k, v in reported.items() if v is None],
                sent_frame_indices=indices or None,
                sent_timestamps=timestamps or None,
            )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise ToolkitError("backend", "Invalid chat completion response") from exc
        return Output(
            answer=message.content,
            tool_calls=message.tool_calls or [],
            requested_fps=inputs.fps,
            effective=effective,
        )
