# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Expose single-turn VLM chat as a Cosmos tool."""

from cosmos_toolkit import Context, Tool

from .client import Input, Output, Settings, VlmClient


class Vlm(Tool):
    name = "vlm"
    summary = "Send one chat turn with text, image or video and return the reply or tool calls"
    Input = Input
    Output = Output
    Settings = Settings

    def create_client(self, ctx: Context, settings: Settings) -> VlmClient:
        return VlmClient(ctx.media.resolve, settings)

    async def execute(self, ctx: Context, inputs: Input, settings: Settings) -> Output:
        return await self.create_client(ctx, settings).chat(**inputs.model_dump(exclude_unset=True))
