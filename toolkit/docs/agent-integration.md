<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Agent integration

The CLI uses one dispatcher for typed tool execution, durable jobs and harness
onboarding. Model serving
remains in [Cosmos Framework](https://github.com/NVIDIA/cosmos-framework). No GPU,
CUDA or model download is needed to install the toolkit.

## One setup command

The release entry point installs and registers one pinned version:

```bash
uvx --from 'cosmos-toolkit==0.1.0' cosmos setup
```

This command requires publication of that release; the PR does not publish to
PyPI. `setup` installs `cosmos-toolkit==<its-own-version>` into a persistent
`uv tool` environment, then runs that installed CLI to register the packaged skill.
The distribution is `cosmos-toolkit`, not the unrelated package named `cosmos`.
For development, an explicit trusted source can override the release source:
`uv run --project toolkit cosmos setup --source "$PWD/toolkit"`.

Use `--host codex` or `--host claude-code` to limit registration. An already
persistent CLI can use `cosmos setup --no-install`. Ensure the reported executable
directory is on the harness PATH, then start a new conversation.

Setup registers a symlink to the installed package's skill under
`~/.agents/skills/cosmos` (Codex) or `~/.claude/skills/cosmos` (Claude Code).
The skill ships in wheels and source distributions. Reruns add no duplicates;
existing user skills and unrelated harness settings are preserved. A failed
registration rolls back links created by that attempt. Ownership is recorded in
`COSMOS_HOME/setup.json`. Setup writes a command-prefix rule under `~/.codex/rules/cosmos.rules`, or merges
`Bash(cosmos:*)` and a scoped media-read entry into Claude Code's user settings.
It preserves unrelated entries, reports every permission, and rolls back its
writes when registration fails. Codex media access and endpoint network access
are reported with `applied: false` and instructions for the active sandbox/provider
policy. Setup never substitutes unrestricted network access for those grants. Restart the harness or
start a new conversation to discover the skill.

The integration uses **CLI transport**: setup does not claim to install an MCP
server. Hermes, OpenHands and DeepSeek registration interfaces are not qualified.
Codex CLI and desktop discovery still require acceptance in the target releases.
Codex skill directories follow the [official skill installation reference](https://developers.openai.com/api/reference/cli).

Setup checks installed plugin tools without sending inference. Add `--probe` to
explicitly authorize a small end-to-end request for each installed tool. It keeps
registration success separate from operational `ready`: an installation with no
model tools is not ready to execute model inference. Plugins implement `check`
and `probe`; an absent probe is an explicit blocker. The optional guide plugin is
not required to discover or invoke another tool.

## Local model deployment

Serve the selected model using the maintained
[Framework serving recipes](https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cookbooks/cosmos3/README.md)
and [setup skill](https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-setup/SKILL.md).
These own supported models, GPU requirements, vLLM/vLLM-Omni/NIM launch commands,
container versions and gated model access. Setup does not download weights or
start a serving container; the onboarding agent follows those recipes after the
developer opts in.

The onboarding agent follows the selected model plugin's help and settings schema
to configure the endpoint and credentials, then runs that tool's readiness check
and authorized probe. Model connection settings belong to the plugin that uses
them; setup only registers the harness skill and provides the Framework handoff.

## Readiness

`cosmos <tool> --help` explains the contract and contacts no backend.
`cosmos <tool> --check` validates settings and invokes the tool's readiness hook.
`--probe` additionally runs its minimal end-to-end request. For multi-action tools,
put these flags on the tool: `cosmos generate --check`.

Readiness returns `tool`, `ready`, `versions`, `capabilities` and `blockers`.
Each blocker identifies a code, message and next action. The plugin's `check`
implementation owns endpoint, model, media and dependency checks; core does not
invent these from arbitrary settings. Capability values and their provenance
belong in the hook result; core reports no guessed model limits. Help, check and
probe write no jobs or call traces. Check must not send inference; probe may.

## Durable calls

Every validated capability invocation first writes
a job to `COSMOS_HOME/jobs.sqlite3`. Default `COSMOS_HOME` is `~/.cosmos`.
For synchronous calls, `result` is the tool output; a sibling `job` contains
the durable record. Human-readable output keeps its original rendering. Python
`dispatch.execute` uses the same pipeline and still returns synchronous output.

```bash
cosmos guide --topic harness --idempotency-key first-guide
cosmos guide --topic harness --async --idempotency-key long-guide
cosmos jobs list
cosmos jobs get JOB_ID
cosmos jobs wait JOB_ID --timeout 60
cosmos jobs cancel JOB_ID
```

Use the actual installed tool in place of `guide`; it is just an offline example.
An async call returns a job record immediately after runner ownership is
acknowledged; a very fast action may already be terminal. The detached Python
runner survives the submitting shell. Its argv contains only a job ID; payloads
and settings are read from the database.

A key identifies one intended call across processes. Repeating the key with the
same resolved input/settings, implementation and deadline duration returns the
existing job. A different snapshot is rejected. Keys are retained for the life of
the database; they are global to this Cosmos home. Non-secret settings are frozen
at submission. Typed secrets are stored as references to their original environment
or configuration source and resolved when the runner starts.

| Event | Durable status |
|---|---|
| Validated call submitted | `running` |
| Output validated | `completed` |
| Tool/contract failure | `failed` |
| Cancellation before possible dispatch, or confirmed by backend | `cancelled` |
| Cancellation/deadline after possible dispatch without confirmation | `unknown` |
| Runner process dies or disappears before claiming a submitted job | `unknown` |

`jobs wait --timeout` exits 4 and only stops waiting. There is no core default deadline. A numeric tool `timeout` setting supplies its
own default; `--timeout` overrides it. Tools without that setting have no deadline. Execution `--timeout` stops
the action; it exits 9 and records `failed` when stopped safely, or `unknown` when
the remote outcome is unconfirmed. SIGTERM/Ctrl-C use the same cancellation rule.
`jobs cancel` sends SIGTERM to a live local runner; inspect or wait for its
terminal state. Runner checks and a terminal cancellation write are serialized. A foreign-host runner is never signalled. Process
start identity prevents PID reuse from being mistaken for the original runner.
An unreachable backend cannot be inferred to have stopped merely because the
runner stopped.

Calls are conservatively marked as possibly dispatched before entering a plugin.
Purely local tools may declare `local_only = True`. Backend adapters should call
`ctx.backend_request()` before network submission, then
`ctx.backend_request(request_id)` when the ID is available. In cancellation
cleanup, call `ctx.cancellation_confirmed()` **only** after the backend confirms
cancellation. This covers a crash between submission and receiving a request ID.
A tool's coroutine must cooperate with cancellation; blocking/suppressed
cancellation cannot be preempted safely by the Python runner.

Use `ctx.observe("progress", {"step": 1, "total": 3})` for progress. Observations
are append-only facts; a supplied stable `record_id` deduplicates retries. Child
calls through `dispatch.execute` automatically inherit `parent_id` and `trace_id`.

Plugin management stays synchronous and unrecorded so catalog, installation and
recovery commands remain available when job storage is unavailable. It produces
no job rows or telemetry files.

The database path can be moved independently of config/media using
`COSMOS_JOBSTORE_PATH=/local/path/jobs.sqlite3`, or `jobstore.path` in config.json.
Detached runners inherit the resolved database path. SQLite WAL requires one host and local storage; known network filesystems are
refused. Transactions serialize idempotency, ownership, observation deduplication,
terminal and cancellation races. Atomic tool calls cannot resume. Workflow resume belongs with a multi-step
workflow implementation that can reuse completed steps. `jobs cancel --force ID`
records `unknown` for an unreachable runner without signalling a foreign process.

## Optional trace exporters

Core sends metadata to installed `cosmos_toolkit.exporters` entry points. Each
entry point loads a zero-argument class implementing `export(event)` and optionally
`flush()`. Events include `job_submitted`, `job_start`, `job_end` and `observation`;
their metadata carries job/parent/trace IDs, tool, time, status and an allowlisted
observation type. User inputs, outputs, prompts, observation bodies and media are
excluded. With no exporter installed, core emits no telemetry and creates no trace
files. Durable call facts remain in SQLite.

Exporter loading and execution run on a bounded daemon queue, outside the action
and its deadline. Import, export and flush errors are logged without changing the
job. A full queue logs dropped events. Process-exit flushing is bounded to one
second; telemetry is best effort, while job facts are authoritative.

The separate [cosmos-traces package](../plugins/traces/pyproject.toml) provides the
NeMo Relay exporter and owns its SDK dependency. Install it into the persistent
CLI environment, for example with `uv pip install --python /path/to/cosmos-python
/path/to/cosmos/toolkit/plugins/traces`. Set `COSMOS_RELAY_CONFIG` to a Relay
configuration file. A private ATOF file sink can retain metadata across calls:

```toml
version = 1
[[components]]
kind = "observability"
enabled = true
[components.config]
version = 4
enable_full_payloads = false
[components.config.atof]
enabled = true
[[components.config.atof.sinks]]
type = "file"
output_directory = "/absolute/private/trace-directory"
filename = "cosmos.atof.jsonl"
mode = "append"
```

Relay owns sinks, retention/rotation and OTLP configuration, including inherited
system settings. Protect local sinks and set their retention policy explicitly.
Nested calls use explicit parent handles and separate scope contexts. A killed
runner can leave an open scope; inspect the durable job for its recovered status.
No exporter or optional SDK is imported on the no-exporter path.

## Verification and limits

Tests use temporary Cosmos/harness homes and real subprocesses.
They cover idempotency races, terminal and runner/cancel races, duplicate
observations, detached execution, shell exit, killed runners, cancel confirmation,
execution versus wait deadlines, parent/child trace correlation, settings snapshots,
secret references, exporter failures and setup preservation/rollback. Packaging
must include the onboarding skill. No test downloads model weights.

A release still needs live acceptance for supported harness versions and a
reference GPU endpoint. No live GPU inference, automatic deployment, built-in
model tool, MCP server, automatic retry of unknown calls, cross-host queue or
backend-request reattachment is claimed by this change. Keep those boundaries
visible during onboarding so an agent can state what is actually ready.
