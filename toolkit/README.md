<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos toolkit

A small Python plugin core with one typed command interface for humans and agents.
The `plugin` manager is itself a `Tool`: built-in and external commands share schema
validation, settings resolution, async execution, JSON results and errors.

Requires Python 3.11+ and Linux or macOS (management writes use POSIX file locks).
The core includes single-turn VLM chat for the CLI and for registered tools.

## Start from this monorepo

From the repository root:

```bash
uv sync --project toolkit --extra dev --extra video
source toolkit/.venv/bin/activate
cosmos --help
cosmos --describe
cosmos plugin search --query guide
cosmos plugin info --name guide
cosmos plugin install --name guide
cosmos guide
cosmos guide --topic harness
```

Install into a dedicated environment: `plugin install`, `update` and `remove` run
uv (or pip) against the Python interpreter running `cosmos`. They can execute
package build code, just like an ordinary Python package install. Catalog browsing
only reads metadata; it neither installs nor imports plugin code.

## Harness skill

[`skills/cosmos/SKILL.md`](skills/cosmos/SKILL.md) is the minimal agent entry point.
Its description identifies Cosmos use cases; its body guides agents to discover
tools, parameters and guide topics as needed through the CLI. Detailed usage stays
in the plugin system.

Copy the `skills/cosmos` directory into the skill directory supported by your
harness, and make the `cosmos` executable available on its process `PATH`. For a
harness without skill discovery, register the skill's description and load its
body when a matching task arises.

## The agent interface

Discover names, inspect schemas, then invoke a command with JSON:

```bash
cosmos --describe
cosmos plugin schema --tool plugin --action search
cosmos plugin search --json '{"query":"guide"}'
cosmos plugin schema --tool guide
cosmos guide --json '{"topic":"harness"}'
```

Invoke each tool directly. For a multi-action tool, include the action name:

```bash
cosmos guide --json '{"topic":"harness"}'
cosmos plugin list --json '{}'
```

For a tool with one command, omit the action from the CLI. In JSON schema
descriptions, its action key is the empty string. Input fields become CLI options;
objects, arrays and numbers can be passed as JSON option values. `--json` replaces
input flags; `--settings-json` supplies non-secret settings overrides. Field names
in JSON and schema descriptions are Python model field names, not aliases.

Commands default to one JSON object on stdout, with a process exit code. For example,
`plugin list` with no installed plugins returns:

```json
{"ok":true,"result":{"plugins":[]}}
```

```json
{"ok":false,"error":{"code":"disabled","message":"Plugin 'guide' is disabled"}}
```

Use `--human` to render the same validated result as indented text with list items:

```bash
cosmos guide --human
cosmos plugin list --human
cosmos --human --describe
cosmos guide --human --json '{"topic":"models"}'
```

The flag works globally, on a tool group or on an individual command. Human output
omits the success envelope and displays errors with their code and message; exit
codes stay the same. `--json` selects input encoding independently of output format.
Agents should use the default JSON output for machine parsing.

`--help` and `--version` are human-readable. Plugin import/constructor prints and execution
prints are redirected to stderr. `--describe`, root help and `plugin list` do not
import plugin modules. Getting a plugin's schemas imports its tool, so constructors
should do no backend or network work. A plugin is trusted Python code, not sandboxed.
Successful commands return their output directly under `result`.

Exit codes are 0 success, 1 execution/installer failure, 2 invalid input, 3
configuration/contract/conflict/invalid catalog, 4 unreachable service or executable, 5 missing
plugin/action, 6 backend error, 7 capacity, 9 timeout, and 130 cancellation. Errors include a stable
string `code` for finer distinctions.

## Single-turn model chat

Set `COSMOS_VLM_ENDPOINT` to the full chat completions URL and `COSMOS_VLM_MODEL`
to the served model ID. An authenticated endpoint uses `COSMOS_VLM_API_KEY` or a
secret reference in `settings.vlm.api_key` in `config.json`.

```bash
cosmos vlm --prompt "Describe a Newton’s cradle."
cosmos vlm --messages '[{"role":"user","content":"Describe a Newton’s cradle."}]' --timeout 300
```

Tools can call `reply = await ctx.vlm.chat(prompt="Describe a Newton’s cradle.")` and
read `reply.answer`. The CLI calls `ctx.vlm.chat` with the settings resolved for
that invocation, including any `--model` and `--timeout` overrides. `COSMOS_VLM_TIMEOUT`
sets the HTTP timeout in seconds (default 120). When a backend rejects a request,
the JSON error includes the HTTP status and up to 512 characters of its message
when available.

For video, pass a local MP4 path or an HTTP(S) URL:

```bash
cosmos vlm --video assets/demos/mp4/physics_newton_cradle.mp4 --prompt "Which ball moves first?"
cosmos vlm --video "$VIDEO_URL" --prompt "Which ball moves first?"
```

`ctx.media.resolve` reads a local image or video in place and encodes it for the
request. The inline limit is 64 MiB per file. HTTP(S) URLs pass through to the
backend, which must be able to retrieve them. `--image` accepts the same input forms.
Tools can call `await ctx.vlm.chat(video=path_or_url, prompt=question)`.

When sending a whole video, the default `openai` profile uses the endpoint's sampling
defaults. To request a rate, select the corresponding deployment with `--backend vllm`
or `--backend cosmos_reason_nim`. Both send `media_io_kwargs.video.fps`.

```bash
cosmos vlm --backend vllm --fps 4 --video assets/demos/mp4/physics_newton_cradle.mp4 --prompt "Which ball moves first?"
```

`requested_fps` records the request. The backend can report actual frame count,
FPS and timestamps in a top-level `effective` object. Omitted values are null
and listed in `effective.not_reported`. In live tests, both vLLM
(`nvidia/Cosmos3-Nano`) and NIM (`nvidia/cosmos3-nano-reasoner`) returned
null for all three observations with both local and HTTPS video inputs.

Use `--tools` to pass a JSON array of function definitions in the OpenAI Chat Completions format.
The result includes `tool_calls` with the call ID, function name and JSON argument string.
The caller decides which functions to run and can pass their results back in
`--messages`. A turn that only requests a tool has `answer: null`.

For a video URL already in `--messages`, repeat the original backend and `--fps`.
For a local file, repeat the original prompt, file and sampling flags. Pass the
assistant message containing the returned `tool_calls` and the matching `tool`
result messages as a JSON array in `--messages-after`. Any prior `--messages`
come first. For example, with that array in `TOOL_EXCHANGE`, run:

```bash
cosmos vlm --backend vllm --video clip.mp4 --fps 4 --prompt "Which ball moves?" \
  --messages-after "$TOOL_EXCHANGE"
```

Install `cosmos-toolkit[video]` for local decoding. With a local video,
`--sample-locally --fps 4` sends timestamped JPEGs selected using the source
frame presentation times. The source indices and times in seconds are returned
in `effective.sent_frame_indices` and `effective.sent_timestamps`. Backend
sampling fields still report only observations from the server.

## Agent guide

The `guide` plugin replaces the echo demo with an offline guide for agents. Install
it with `cosmos plugin install --name guide`, then run `cosmos guide`. It uses the
same typed tool contract as any external plugin and needs no model endpoint.

```bash
cosmos guide --topic harness
cosmos guide --json '{"topic":"recipes"}'
cosmos guide --json '{"topic":"models"}'
```

Topics are `overview` (default), `harness`, `recipes`, `models`, `plugins` and
`troubleshooting`. Results contain a topic index, ordered steps, executable command
examples as argv arrays, and relevant resources. Repository-relative resource paths
refer to the Cosmos landing repository. The guide routes model and recipe questions
to their maintained references rather than duplicating model specifications.

A harness with subprocess execution can discover tool schemas, map them into its
own function-calling interface, and call each tool directly with `--json`. No specific
agent SDK or provider is required. Help returns guidance only; it does not fetch
resources, run recipes, install packages or invoke a model.

Existing echo installations are not migrated automatically. Remove the old plugin
with `cosmos plugin remove --name example` if it was previously installed.
If you installed the earlier `help` plugin, remove it with
`cosmos plugin remove --name help` and install `guide` instead.

## Plugin management

```bash
cosmos plugin list
cosmos plugin search --query guide
cosmos plugin info --name guide
cosmos plugin install --name guide
cosmos plugin disable --name guide
cosmos plugin enable --name guide
cosmos plugin update --name guide
cosmos plugin remove --name guide
```

Installed and on-disk plugins are enabled unless explicitly disabled. Disabling
blocks their command execution and schema loading without uninstalling them.
`--describe` still shows their metadata. Enabling validates the plugin's tools,
API version and compatibility, and refuses duplicate or reserved tool names.
The built-in `plugin` tool cannot be replaced by an external registration.

`install --no-enable` installs a plugin in the disabled state. Updating preserves
that state. If validation after installation fails, the installed plugin stays
disabled with its recorded source. If uninstall fails, it stays disabled. Removal
keeps tool settings. A package shared by multiple plugins is not uninstalled;
disable the individual plugin instead. On-disk plugins are disabled through this
manager and removed by removing their folder/path entry, not by pip.

Management operations serialize with a process lock and write configuration via
atomic replacement. A broken external import or tool-specific setting does not
block the manager. Malformed JSON configuration must be corrected in the file;
the manager does not discard it automatically. Tool names are globally unique,
even when one claimant is disabled.

## In-repository catalog and remote access

[`catalog.json`](catalog.json) is committed alongside the toolkit. It describes
plugins stored in the monorepo, including their package directory, manifest path,
tool references, toolkit version range, and manifest SHA-256 digest. The agent guide
plugin is the initial entry.

From an editable source checkout, the CLI defaults to this local catalog and
installs directly from its local package directory. No catalog server is needed.
A packaged CLI defaults to the published copy at:

```text
https://raw.githubusercontent.com/NVIDIA/cosmos/main/toolkit/catalog.json
```

That address becomes usable after these files are published there. For a fork or
an alternative catalog, explicitly select its local file or published HTTPS URL:

```bash
cosmos --catalog /path/to/cosmos/toolkit/catalog.json plugin search
COSMOS_CATALOG=https://raw.githubusercontent.com/OWNER/cosmos/BRANCH/toolkit/catalog.json cosmos plugin search
```

A source can also be stored under `catalog` in configuration. Source precedence is
`--catalog` > `COSMOS_CATALOG` > configuration > the local checkout/published default.
There is one selected catalog per invocation. HTTPS fetching does not send login
credentials. Successfully validated indexes are cached under `~/.cosmos/cache/`;
a transport failure can use the saved copy, reported as `cached_at`. HTTP errors
and invalid indexes are errors rather than silently using an old index. Cache
entries are specific to the source URL; redirects are checked before following.

For remote installation, the catalog names a Git repository and revision. The
installer fetches that revision, resolves it to an immutable commit, and checks
the plugin's manifest digest and metadata against the catalog. It then installs
the package subdirectory using that commit, and records the commit in local
state. Git can use existing host credentials, but never prompts for them. A
catalog entry is metadata, not a code review or a package integrity signature.

Regenerate the catalog after changing manifests or adding a plugin package:

```bash
python -m cosmos_toolkit.catalog \
  --root . \
  --repository https://github.com/NVIDIA/cosmos.git \
  --revision main \
  --output toolkit/catalog.json
```

Run this from the monorepo root. The builder reads `cosmos-plugin.toml` files
without imports. Each plugin must have a containing `pyproject.toml`. A manifest
with `listed = false` is omitted. Duplicate plugin names and invalid manifests
fail generation. For release catalogs, set `--revision` to the published commit.
Changing implementation code alone does not require regenerating manifest digests.

## Write a plugin

A plugin package depends on `cosmos-toolkit` and registers a manifest package:

```toml
[project.entry-points."cosmos.plugins"]
guide = "cosmos_guide"
```

Put `cosmos-plugin.toml` inside that importable package, and include it in the wheel:

```toml
name = "guide"
summary = "Agent guidance for Cosmos"
distribution = "cosmos-agent-guide"
requires_toolkit = ">=0.1,<0.2"

[tools]
guide = "cosmos_guide:Guide"
```

One package can declare multiple tools. Each reference points to a zero-argument
`Tool` subclass or a `Tool` instance, whose `name` matches the registration key.

The working implementation is in
[`examples/guide/src/cosmos_guide/__init__.py`](examples/guide/src/cosmos_guide/__init__.py).
It declares Pydantic `Input` and `Output` models and implements:

```python
async def execute(self, ctx: Context, inputs: Input, settings: Empty) -> Output:
    guide = GUIDES[inputs.topic]
    return Output(
        topic=inputs.topic,
        topics={name: entry.title for name, entry in GUIDES.items()},
        **guide.model_dump(),
    )
```

For subcommands, define `actions = {"name": Action(Input, Output, async_handler,
"Summary")}` instead of overriding `execute`. Each handler takes the same
`(ctx, inputs, settings)` arguments. `ctx.runtime` provides the runtime. The
manager in [`management.py`](src/cosmos_toolkit/management.py) is a working example
of a multi-action tool. Tool `api_version` currently defaults to 1.

For entry-point-only packages without a manifest:

```toml
[project.entry-points."cosmos.tools"]
guide = "cosmos_guide:Guide"
```

These are grouped by distribution name in `plugin list`. Matching manifest and
entry-point references from the same distribution count once. Different owners
or conflicting references are errors.

For development without installation, set `COSMOS_PLUGIN_PATH` to a directory
whose children are importable packages containing `cosmos-plugin.toml`:

```bash
COSMOS_PLUGIN_PATH="$PWD/toolkit/examples/guide/src" cosmos guide --topic harness
```

Multiple roots are separated by the platform's path separator (`:` on Linux/macOS).
Import roots are appended to `sys.path`; choose unique Python package names.
Plugins share the CLI's environment and dependency versions. Restart the process
after changing installed code; in-process hot reload is not supported.

## Settings and state

State lives under `~/.cosmos` (override with `COSMOS_HOME`). `config.json` contains:

```json
{
  "catalog": "/path/to/cosmos/toolkit/catalog.json",
  "plugins": {"guide": {"disabled": false}},
  "settings": {}
}
```

Settings precedence is invocation overrides > `COSMOS_<TOOL>_<FIELD>` >
configuration > Pydantic defaults. Declare settings using `Tool.Settings`.
Names use lowercase letters, digits and hyphens; environment names replace
hyphens with underscores. Input/settings field names must not overlap; `json`,
`settings_json`, `human`, and `help` are reserved by the CLI. Mark credentials as Pydantic
`SecretStr`/`SecretBytes`. Secret settings have no CLI flags and cannot be passed
through JSON overrides. In config.json use a reference such as `{"env":"MODEL_KEY"}`
or `{"file":"/run/secrets/model-key"}`. A literal credential exits with status 3. Typed secrets in
outputs are redacted, but plugin authors must not embed credentials in plain
strings or their own stderr diagnostics.

## Development checks

```bash
uv sync --project toolkit --extra dev --extra video
uv run --project toolkit ruff check toolkit
uv run --project toolkit ruff format --check toolkit
uv run --project toolkit pytest -q toolkit/tests
(cd toolkit && uv build)
```

Tests exercise the unified dispatcher, generated flags, JSON input and output,
settings precedence, broken-plugin recovery, duplicate ownership, compatibility,
locks, catalog generation and drift, HTTPS redirects/cache fallback, and pinned
installation commands. They use temporary homes and mocked HTTP, not a live
catalog. The guide plugin is also exercised through discovery, schemas and the dispatcher.

Source is licensed under [OpenMDW-1.1](LICENSE), matching the monorepo.
