<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Agent integration

This extends PR #409's direct CLI and shared dispatcher. It implements the durable
call and onboarding portions of the draft design (§4, §5, §7 and §8). Model serving
remains in [Cosmos Framework](https://github.com/NVIDIA/cosmos-framework). No GPU,
CUDA or model download is needed to install the toolkit.

## One setup command

From this checkout, install a persistent CLI and register the packaged onboarding
skill with detected Codex and Claude Code installations:

```bash
uv run --project toolkit cosmos setup --source "$PWD/toolkit"
```

Use `--host codex` or `--host claude-code` to limit registration. An already
persistent CLI can use `cosmos setup --no-install`. Setup uses `uv tool install`
for the persistent environment and then invokes that environment's CLI to
register its own packaged skill. It does not link to an ephemeral `uvx` cache.
Ensure the reported executable directory is on the harness process's PATH.

For a release, pass a trusted, version-pinned wheel/package source with `--source`.
The distribution is `cosmos-toolkit`; the command is `cosmos`. Do not install the
unrelated PyPI distribution named `cosmos`. This branch does not establish PyPI
ownership or advertise a published release.

Setup registers a symlink to the installed package's skill under
`~/.agents/skills/cosmos` (Codex) or `~/.claude/skills/cosmos` (Claude Code).
The skill ships in wheels and source distributions. Reruns add no duplicates;
existing user skills and unrelated harness settings are preserved. A failed
registration rolls back links created by that attempt. Ownership is recorded in
`COSMOS_HOME/setup.json`. No permission policy is widened. Restart the harness or
start a new conversation to discover the skill.

This follows PR #409's **CLI transport**: setup does not claim to install an MCP
server. Hermes, OpenHands and DeepSeek registration interfaces are not qualified.
Codex CLI and desktop discovery still require acceptance in the target releases.
Codex skill directories follow the [official skill installation reference](https://developers.openai.com/api/reference/cli).

Setup probes installed plugin tools and reports readiness per tool. It keeps
registration success separate from operational `ready`: an installation with no
model tools is not ready to execute model inference. Plugins implement `check`
and `probe`; an absent probe is an explicit blocker. The optional guide plugin is
not required to discover or invoke another tool.

## Existing and local model endpoints

Serve the selected model using the maintained
[Framework serving recipes](https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cookbooks/cosmos3/README.md)
and [setup skill](https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-setup/SKILL.md).
These own supported models, GPU requirements, vLLM/vLLM-Omni/NIM launch commands,
container versions and gated model access. Setup does not download weights or
start a serving container; the onboarding agent follows those recipes after the
developer opts in.

Register an endpoint after it starts:

```bash
cosmos setup --no-install --host codex --local \
  --endpoint http://localhost:8000/v1 --model YOUR_ADVERTISED_MODEL_ID
```

For authenticated endpoints, add `--api-key-env VARIABLE_NAME`. The stored profile
contains an environment reference, never the key. Setup checks `GET /models`,
authentication and the advertised model ID, without following redirects or sending
inference. It distinguishes secret, authentication, endpoint and model blockers.
`inference_verified: false` is intentional: metadata does not prove inference.

Endpoint profiles are connection metadata in `config.yaml` under `endpoints.local`
or `endpoints.default`. They do not silently override arbitrary plugin settings.
For the built-in `vlm` and `generate` tools, `cosmos configure --endpoint URL` reads
the server's metadata routes and binds the functions it serves in their settings. A base
URL takes an action bound to another server only when its model is known to run it, the
server is a NIM, or the model bound there is known not to run it; the result lists the
others under `skipped`. A full route URL binds only the functions that post to it.
The onboarding agent inspects the selected model plugin's actual settings schema,
binds the endpoint/model using that contract, runs its check/probe and executes
the first task. No inference plugin ships in PR #409 or this change.

## Readiness

`cosmos <tool> --help` explains the contract and contacts no backend.
`cosmos <tool> --check` validates settings and invokes the tool's readiness hook.
`--probe` additionally runs its minimal end-to-end request. For multi-action tools,
put these flags on the tool: `cosmos generate --check`.

Readiness returns `tool`, `ready`, `versions`, `capabilities` and `blockers`.
Each blocker identifies a code, message and next action. The plugin's `check`
implementation owns endpoint, model, media and dependency checks; core does not
invent these from arbitrary settings. Capability values and their provenance
belong in the hook result; core reports no guessed model limits. A tool with
several actions is not ready, and runs no probe, when `capabilities[action]` is
false for every action its check covers. Help, check and probe write no jobs or
call traces. Check must not send inference; probe may.

The built-in `vlm` and `generate` checks report the status of the configured functions, with
no discovery: they read the endpoint's `/v1/models` and nothing else. For each function they
give its endpoint, model and backend; whether the endpoint answers, accepts the API key and
serves the model; the model's `max_model_len` when the server gives it; and the server's name
and version as `cosmos configure` stored them. When `config.yaml` gives generate actions
settings of their own, as `cosmos configure` writes them, `generate --check` checks each
configured action, lists them under `functions` and sets `capabilities[action]` to whether
that action's binding has no blocker, its model is not known unable to run it and the call
does not refuse its backend; actions
with the same settings share one request. An action with neither settings of its own nor an
endpoint set for the whole tool is not configured and is left out; any other whose settings
do not resolve is a blocker. Otherwise the check covers one binding, as does
`cosmos generate <action> --check`, which checks that action with its setting flags. An
endpoint is
blocked when its path has no `/v1` and is a server root or a prefix the server lists models
under (calls post to it as given), does not answer, rejects or requires an API key, gives no
model list, or does not serve the model. The `nim` backend sends no model, so its check takes
the NIM's own. A check sends nothing to the function's route, so it cannot tell that the
server serves that route: a chat endpoint set for `generate` passes. Blockers name the
config file; flags and `COSMOS_<TOOL>_<FIELD>` override the file. `generate` capabilities
come from the Cosmos3 workflows in `docs/reference/models.md`: no checkpoint edits images, the
single-purpose text-to-image and image-to-video checkpoints run only their own action, and
Cosmos3-Edge does not run `transfer`. `image-edit` with a Cosmos3 model is refused before the
request, and `cosmos generate <action> --check` is not ready for an action its model is known
not to run or whose call refuses its backend. Their jobs
record the server `cosmos configure` stored for their endpoint, with no request: its name,
version, the model, whether `configure` bound that model (unknown for another), `max_model_len`
and revision, as a `server` observation, so
each result names what it ran against. A job on an endpoint `configure` never read records
none.

## Durable calls

Every validated tool/action invocation, including management actions, first writes
a job to `COSMOS_HOME/jobs.sqlite3`. Default `COSMOS_HOME` is `~/.cosmos`.
PR #409's synchronous `result` remains the tool output; a sibling `job` contains
the durable record. Human-readable output keeps its original rendering. Python
`dispatch.execute` uses the same pipeline and still returns synchronous output.

```bash
cosmos guide --topic harness --idempotency-key first-guide
cosmos guide --topic harness --async --idempotency-key long-guide
cosmos jobs list
cosmos jobs get JOB_ID
cosmos jobs wait JOB_ID --timeout 60
cosmos jobs cancel JOB_ID
cosmos jobs resume JOB_ID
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
at submission. Typed secrets are stored as references, never values: the environment
variable, or the reference `config.yaml` held for the call at submission, from the same read
of the file as the call's other settings. They are resolved when the runner starts; a job
that recorded no reference reads none from `config.yaml` later.

Plugins that inherit a model binding can implement `snapshot_settings` and
`restore_settings`. Video chat records the VLM binding and Action records the
Generate image2video binding when the job is submitted. A retry with a different
model, endpoint or credential reference requires a new idempotency key.
Local Video actions run without VLM settings. Other plugins that call `ctx.vlm`
without passing settings read the VLM configuration on first use.

Job history is for a single user. The local SQLite database keeps signed media
links in inputs, observations and results. A plugin resuming a job can read a
download link recorded by an earlier attempt. Idempotency checks compare the full
request. Anyone who receives a job report or a copy of the database can use
unexpired links. Keep both private. Diagnostic traces contain only metadata.

Use secret settings for passwords and API keys. Cosmos rejects media URLs with
user credentials or explicit password or API key parameters and redacts those URLs
in observations and results. For a model endpoint with a token in the query, use
`config.yaml` or `COSMOS_<TOOL>_ENDPOINT`. The job stores the base URL and a
reference to the original setting. Execution stops if that setting changes or
disappears. Backend errors omit the API key and gateway tokens from the request URL.
If an older job stored its links separately, submit a new job with
the original links.

| Event | Durable status |
|---|---|
| Validated call submitted | `running` |
| Output validated | `completed` |
| Tool/contract failure | `failed` |
| Cancellation before possible dispatch, or confirmed by backend | `cancelled` |
| Cancellation/deadline after possible dispatch without confirmation | `unknown` |
| Runner process dies or disappears before claiming a submitted job | `unknown` |

`jobs wait --timeout` exits 4 and only stops waiting. Each tool defaults to a 600-second execution deadline; plugins can set
`Tool.default_timeout`, and callers can override it with `--timeout`. Execution `--timeout` stops
the action; it exits 9 and records `failed` when stopped safely, or `unknown` when
the remote outcome is unconfirmed. SIGTERM/Ctrl-C use the same cancellation rule.
`jobs cancel` persists a cancellation request and the runner polls it; inspect or
wait for its terminal state. A foreign-host runner is never signalled. Process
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

SQLite WAL requires one host and local storage; known network filesystems are
refused. Transactions serialize idempotency, ownership, observation deduplication,
terminal races and resume. Attempt numbers fence stale writes after resume.
Atomic tools cannot resume. An action must explicitly provide `Action(...,
resume=callback)`; that callback reads prior observations and reuses completed
work. Resume keeps the job ID and history, clears the former runner and advances
the attempt once. A changed implementation/schema is rejected. This is a recovery
seam for plugin workflows, not a new built-in workflow engine.

## Retained traces and NeMo Relay

Every executed call writes metadata-only JSONL under
`COSMOS_HOME/traces/<job_id>.jsonl`. Events carry job/parent/trace IDs, attempt,
tool, time and status. Inputs, outputs, prompts, exception text and media are not
sent to telemetry. Job facts separately retain inputs, redacted settings, outputs
and backend IDs for recovery; protect the Cosmos home accordingly.

Enable NeMo Relay in the same persistent environment:

```bash
uv pip install 'nemo-relay==0.11.3'
export COSMOS_RELAY_CONFIG=/absolute/path/to/relay.toml
```

Alternatively install the toolkit's `traces` extra. The published SDK is pinned;
its main-branch documentation may describe a newer version. Example `relay.toml`:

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

Create the sink directory with private permissions. Relay also merges system
configuration; inspect it if other exporters or plugins activate. The SDK receives
only allowlisted metadata even when its full-payload setting is enabled. Nested
calls share Relay scope hierarchy; detached processes correlate through the
Cosmos trace/job/parent IDs in span metadata. OTLP destinations and additional
exporters are configured through Relay's own supported configuration.

Exporter initialization/flush failures are logged and leave job results unchanged;
local metadata traces continue. Export waits are bounded. Local trace write
failures also log degraded coverage; they cannot fail an otherwise successful
call. A killed process can leave an open Relay scope: the durable `unknown` job
is authoritative. Files append across retries/resumes and are retained until
explicitly archived/deleted; automatic rotation and a retention policy are not
implemented. Local trace files are independent of Relay availability.

## Verification and limits

Tests use temporary Cosmos/harness homes, mock endpoints and real subprocesses.
They cover idempotency races, terminal/resume races, stale writers, duplicate
observations, detached execution, shell exit, killed runners, cancel confirmation,
execution versus wait deadlines, retained parent/child traces, settings snapshots,
secret references, exporter failures and setup preservation/rollback. Packaging
must include the onboarding skill. No test downloads model weights.

A release still needs live acceptance for supported harness versions and a
reference GPU endpoint. No live GPU inference, automatic deployment, built-in
model tool, MCP server, automatic retry of unknown calls, cross-host queue or
backend-request reattachment is claimed by this change. Keep those boundaries
visible during onboarding so an agent can state what is actually ready.
