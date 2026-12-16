# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline, structured guidance usable from any agent harness with process execution."""

from typing import Literal

from pydantic import Field

from cosmos_toolkit import Context, Empty, Tool

Topic = Literal["overview", "harness", "recipes", "models", "plugins", "troubleshooting"]


class Input(Empty):
    topic: Topic = Field(
        default="overview", description="Guidance topic; defaults to agent startup"
    )


class Command(Empty):
    purpose: str
    argv: list[str]


class Resource(Empty):
    title: str
    location: str


class GuideContent(Empty):
    title: str
    steps: list[str]
    commands: list[Command] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)


class Output(GuideContent):
    topic: Topic
    topics: dict[str, str]


GUIDES: dict[str, GuideContent] = {
    "overview": GuideContent(
        title="Start using Cosmos from an agent",
        steps=[
            "Identify the user's task, available inputs, compute budget and desired artifacts.",
            "Run cosmos --describe to discover local tool names without importing plugin code. "
            "Inspect the selected tool with plugin schema before invoking it.",
            "Use the harness topic for the process/JSON protocol. No particular agent SDK, "
            "MCP server or model provider is required; the harness needs process execution.",
            "Use recipes for generation, reasoning, training, simulation or evaluation tasks; "
            "use models to find authoritative model inputs, outputs and generation settings.",
            "Discover capabilities at runtime. This toolkit manages typed commands and plugins; "
            "model inference and recipe execution require their own tools or Cosmos Framework.",
        ],
        commands=[
            Command(purpose="Discover available tools", argv=["cosmos", "--describe"]),
            Command(
                purpose="Read harness protocol",
                argv=["cosmos", "guide", "execute", "--topic", "harness"],
            ),
            Command(
                purpose="Find a recipe", argv=["cosmos", "guide", "execute", "--topic", "recipes"]
            ),
        ],
    ),
    "harness": GuideContent(
        title="Integrate Cosmos into any agent harness",
        steps=[
            "Launch cosmos as a subprocess using an argv array. Keep user content in JSON "
            "arguments rather than interpolating it into shell commands.",
            "Discover tools with --describe, then obtain input_schema, output_schema and "
            "settings_schema with plugin schema. JSON fields use Python field names.",
            "Expose each tool/action to your harness using its input schema. Invoke cosmos "
            "<tool> [command] --json <inputs>. The default command is execute and may be omitted. "
            "Use vlm execute for chat and guide execute for this guide. Multi-action tools "
            "without a default execute action need an explicit command.",
            "Serialize inputs with your JSON library into one --json argument; do not mix "
            "it with input flags. Pass non-secret settings with their own flags.",
            "Parse the single JSON object on stdout and check ok and the process exit code. "
            "Successful calls return the tool output under result; failures return error. "
            "Treat stderr as diagnostics. --help and --version output is human-readable.",
            "Keep default JSON output for machine parsing. Add --human when displaying a "
            "result for a person; this changes rendering only and can be combined with --json.",
            "Pass credentials through environment or config as declared by the settings schema. "
            "Secret settings cannot be supplied with CLI flags. Settings "
            "precedence is flags > COSMOS_<TOOL>_<FIELD> > config > model defaults.",
            "Use a dedicated Python environment for plugins. Set COSMOS_HOME to isolate state "
            "between harnesses when needed. Restart processes after installed code changes.",
        ],
        commands=[
            Command(
                purpose="Inspect the guide tool's JSON schemas",
                argv=["cosmos", "plugin", "schema", "--tool", "guide"],
            ),
            Command(
                purpose="Call a tool with structured inputs",
                argv=[
                    "cosmos",
                    "guide",
                    "execute",
                    "--json",
                    '{"topic":"overview"}',
                ],
            ),
        ],
    ),
    "recipes": GuideContent(
        title="Find and run the right Cosmos recipe",
        steps=[
            "Open COOKBOOK.md in the Cosmos landing repository and choose a recipe by objective: "
            "inference, post-training, distillation, simulation or evaluation.",
            "Filter using the cookbook's industry and GPU-budget legends. Match the recipe's "
            "hardware, model access, input data and environment requirements to the user's setup.",
            "Follow the selected recipe into Cosmos Framework. Read that checkout's AGENTS.md "
            "and relevant .agents/skills/ instructions before running or changing a recipe.",
            "Use the recipe's actual commands and validation steps. Report artifact locations "
            "and observed results; do not assume a recipe is an installed cosmos command.",
        ],
        resources=[
            Resource(
                title="Cosmos landing repository", location="https://github.com/NVIDIA/cosmos"
            ),
            Resource(
                title="Recipe catalog (relative to landing repository)", location="COOKBOOK.md"
            ),
            Resource(title="Cosmos Framework", location="https://nvda.ws/4zRE0Md"),
            Resource(title="Data curation", location="https://github.com/NVIDIA/cosmos-curator"),
            Resource(title="Evaluation", location="https://github.com/NVIDIA/cosmos-evaluator"),
        ],
    ),
    "models": GuideContent(
        title="Choose and configure a Cosmos model",
        steps=[
            "Read docs/reference/models.md in the Cosmos landing repository for model sizes, "
            "supported inputs/outputs and generation settings. Follow its checkpoint links "
            "for access conditions and model-specific instructions.",
            "Match the task, input modalities, output artifacts and available hardware before "
            "selecting a checkpoint or serving backend. Confirm current facts in those sources.",
            "Use the cookbook to find the matching inference or serving recipe. Read Framework "
            "instructions before executing it; do not infer a CLI command from a model name.",
            "For an existing endpoint, inspect the installed tool's settings schema for its "
            "URL, model and credential fields. Use cosmos vlm execute for a chat turn or call "
            "ctx.vlm.chat from a registered tool.",
        ],
        resources=[
            Resource(
                title="Cosmos landing repository", location="https://github.com/NVIDIA/cosmos"
            ),
            Resource(
                title="Model reference (relative to landing repository)",
                location="docs/reference/models.md",
            ),
            Resource(
                title="Recipe catalog (relative to landing repository)", location="COOKBOOK.md"
            ),
        ],
    ),
    "plugins": GuideContent(
        title="Discover and manage Cosmos capabilities",
        steps=[
            "A plugin is an installable package providing one or more tools. A tool is a "
            "command; an action is its optional subcommand. plugin is the built-in manager.",
            "plugin list shows local plugins; plugin search queries the selected catalog. "
            "Read plugin info to inspect the source, tool registrations and compatibility "
            "before installing. Catalog browsing does not import external plugin code.",
            "Install into the Python environment running cosmos. Installation can execute "
            "package build code; loaded plugins run as trusted Python in that same process.",
            "After installation, discover tools and inspect schemas. Enabling validates tools; "
            "disabling blocks execution and schema loading without uninstalling the package.",
            "Select a catalog with --catalog, COSMOS_CATALOG or configuration. "
            "Use COSMOS_PLUGIN_PATH for local development without package installation.",
        ],
        commands=[
            Command(purpose="List local plugins", argv=["cosmos", "plugin", "list"]),
            Command(purpose="Search available plugins", argv=["cosmos", "plugin", "search"]),
            Command(
                purpose="Inspect guide's catalog entry",
                argv=["cosmos", "plugin", "info", "--name", "guide"],
            ),
        ],
    ),
    "troubleshooting": GuideContent(
        title="Recover from command failures",
        steps=[
            "Read error.code from the JSON response. Exit statuses: 1 execution/installer, "
            "2 invalid input, 3 configuration/contract/conflict/invalid catalog, "
            "4 unreachable service or executable, 5 missing plugin/action, "
            "6 backend_error (inspect details and correct the request), "
            "7 capacity (retry later), 9 timeout (check --timeout), 130 cancellation.",
            "For invalid_input, inspect the schema, correct field names/types and required "
            "values, then retry. Do not mix --json with input flags or pass secret overrides.",
            "For not_found, run --describe and plugin list. Search the catalog if the needed "
            "plugin is absent. For disabled, enable the named plugin when appropriate.",
            "For plugin_load or incompatible, inspect plugin list and toolkit requirements. "
            "A broken plugin import does not prevent manager commands; disable it or fix its "
            "environment. Tool names must have unique owners, including disabled plugins.",
            "For configuration errors, inspect COSMOS_HOME/config.yaml (default ~/.cosmos). "
            "Malformed YAML must be repaired in the file. Keep credentials out of diagnostics.",
            "For catalog or transport failures, check the selected source and connectivity. "
            "For busy, wait for the active management operation to finish. Do not blindly "
            "retry installations or other actions with side effects.",
        ],
        commands=[
            Command(purpose="Inspect local plugin health", argv=["cosmos", "plugin", "list"])
        ],
    ),
}


class Guide(Tool):
    name = "guide"
    summary = "Get structured agent guidance for using Cosmos from any harness"
    Input = Input
    Output = Output
    settings_from_config = False

    async def execute(self, ctx: Context, inputs: Input, settings: Empty) -> Output:
        guide = GUIDES[inputs.topic]
        return Output(
            topic=inputs.topic,
            topics={name: entry.title for name, entry in GUIDES.items()},
            **guide.model_dump(),
        )
