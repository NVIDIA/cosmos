# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""First-party tools shipped with the toolkit."""

from .contracts import Tool


def builtin_tools() -> dict[str, Tool]:
    from .generate import GENERATE_TOOL
    from .generate_resources import RESOURCES
    from .management import PLUGIN_TOOL
    from .vlm import VLM_TOOL

    # Job signatures hash the handler module. Register guidance outside it.
    GENERATE_TOOL.resources = RESOURCES
    return {
        GENERATE_TOOL.name: GENERATE_TOOL,
        PLUGIN_TOOL.name: PLUGIN_TOOL,
        VLM_TOOL.name: VLM_TOOL,
    }
