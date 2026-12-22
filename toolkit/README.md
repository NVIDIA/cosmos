<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos toolkit

A small Python plugin core with one typed command interface for humans and agents.
The `plugin` manager is itself a `Tool`: built-in and external commands share schema
validation, settings resolution, async execution, JSON results and errors.
The built-in `generate` command calls model endpoints through clients in the core package.
Model deployment and workflow definitions belong in plugins or Cosmos Framework.

Requires Python 3.11+ and Linux or macOS (management writes use POSIX file locks).
The core includes single-turn VLM chat for the CLI and for registered tools.
It includes durable SQLite jobs, retained call traces and CLI harness onboarding.
See [agent integration](docs/agent-integration.md) for setup, recovery and NeMo Relay.

## Command syntax

Registered tools use `cosmos <tool> [command] [flags] [arguments]`.
Use `cosmos <tool> --help` to list commands, then
`cosmos <tool> <command> --help` to inspect a named command. A tool with a default
execution action accepts its name or lets you omit it. An unnamed action is available
directly and through the `execute` alias when that name is free. Set
`Tool.default_command` to customize the alias or select one of the tool's named actions.

```bash
cosmos vlm guide
cosmos vlm --help
cosmos vlm --prompt "Describe a Newton's cradle."
cosmos vlm execute --prompt "Describe a Newton's cradle."
cosmos vlm --check
cosmos generate --check
cosmos generate image2video --help
```

The short forms `cosmos vlm --prompt ...` and `cosmos guide --topic ...` invoke
the default command. The framework reserves the `guide` and `probe` subcommands.
Use `--check` for tool readiness. Action-specific `--check` and `--probe` accept
setting overrides, for example `cosmos vlm execute --check --endpoint URL`.
Help, discovery, and checks do not submit inference. A probe may send a minimal
request when the tool implements one. A tool without a probe reports
`probe_unavailable` after its readiness check passes.
Framework commands (`configure`, `jobs`, `setup`) are listed separately from tools.

## Start from this monorepo

From the repository root:

```bash
uv sync --project toolkit --extra dev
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

## Configure a server

`cosmos configure --endpoint URL` reads what a server says about itself and binds the
functions it serves in `config.yaml`. It sends no inference: it reads `/v1/models`,
`/v1/metadata` (a NIM's `model_type`), the version (`/version`, or `/v1/version` on a NIM)
and the routes in `/openapi.json`.

```bash
cosmos configure --endpoint http://localhost:8000/v1   # a vLLM reasoner: vlm
cosmos configure --endpoint http://localhost:8001/v1   # vLLM-Omni: the generate actions
cosmos --help                                          # what is configured
cosmos generate --check
```

| Server | How configure knows it | What it binds |
|---|---|---|
| vLLM | models `owned_by` `vllm`, no media routes | `vlm` with backend `vllm` |
| vLLM-Omni | models `owned_by` `vllm`, `/v1/images/*` or `/v1/videos*` routes | `text2image` with `openai.images.generations`; `image2video`, `predict` and `transfer` with `openai.video.sync` (`openai.video.async` without `/v1/videos/sync`); `image-edit` with `openai.images.edits` |
| TensorRT-LLM | models `owned_by` `tensorrt_llm` | the same routes, with `trtllm.images.generations` for `text2image`; a server with only chat routes is `vlm` with backend `openai` |
| NIM | `/v1/metadata` gives a `model_type` | `generator`: `text2image`, `image2video`, `predict` and `transfer` with `nim`; `reasoner`: `vlm` with `cosmos_reason_nim` |

A server that lists several models needs `--model`. An API key comes from
`--api-key-env VARIABLE` and is stored as a reference, never as its value; without it, the
functions configure binds get `api_key: null` and send no key, although `COSMOS_<TOOL>_API_KEY`
in the environment still sets one key for every function. Actions the model is known not to run
are skipped: no Cosmos3 checkpoint edits images, the single-purpose text-to-image and
image-to-video checkpoints run only their own action, and Cosmos3-Edge does not run `transfer`.
For the rest, Cosmos3 policy checkpoints included, configure goes by the server's routes, as
below.

Each run binds the functions of one server and keeps the others, and the other settings of the
functions it binds. It never removes a binding: a function a server no longer serves stays
bound until `config.yaml` is edited. A route list does not say what a model runs: vLLM-Omni
lists every media route whatever model it serves. So a base URL takes an action bound to
another server only when its model is known to run it (a Cosmos3 checkpoint that runs it), the
server is a NIM, or the model bound there is known not to run it; the others are listed under
`skipped`. A full route URL binds only the functions that post to it, from any server:
configure an image-editing deployment beside Cosmos3 with
`--endpoint http://localhost:8002/v1/images/edits`, or a chat model on vLLM-Omni with its
`/v1/chat/completions` URL. For a server other than a NIM, configure reads the POST routes in
`/openapi.json`: a `/v1` base URL binds, in one run, what the table gives for those routes, less
what the rules above skip or hold. When `/openapi.json` gives no route list, such a server is
configured once per route, with that route's full URL; `/v1/videos/sync` binds `image2video`,
`predict` and `transfer` at once. The table was checked against live servers: vLLM 0.21.0,
vLLM-Omni 0.31.0, TensorRT-LLM 1.4.0rc4 and the Cosmos3 NIM 2.2.0, except the
`openai.video.async` fallback, which none of them needed. The rule for actions bound to another
server was checked with two vLLM-Omni servers.

Calls use the configuration with no discovery. `--backend`, `--endpoint` and `--model`
override it for one call, as `COSMOS_<TOOL>_<FIELD>` does for every call; configure's result
names any of those set in the environment. No check compares a backend with the routes the
server serves. An API key in `config.yaml` goes only to the origin (scheme, host and port) of
the endpoint `config.yaml` gives the same function, an action's settings over the tool's. A
call whose `--endpoint` or `COSMOS_<TOOL>_ENDPOINT` names another origin is refused before
anything is sent, as is one whose function has a key in `config.yaml` and no endpoint there.
Such a call sets its own key in `COSMOS_<TOOL>_API_KEY`, empty for none, or the server is bound
in `config.yaml`, as `cosmos configure` does. A full route URL is posted to as given, whatever
the backend.
`cosmos <tool> --check` reports each configured function's status: see [Single-turn model
chat](#single-turn-model-chat).

## Generate a video

Run `cosmos configure --endpoint` with the generator's URL, or set
`COSMOS_GENERATE_ENDPOINT` to its `/v1` base URL and `COSMOS_GENERATE_MODEL` to its model ID;
both apply to every generate action, which adds its own route. When required, use
`COSMOS_GENERATE_API_KEY`.

```bash
cosmos generate image2video --image first.jpg --prompt "The camera moves forward." --output clip.mp4
```

For an asynchronous video endpoint, set the endpoint to its create URL (for example
`/v1/videos`) and select `--backend openai.video.async`. The action polls and downloads
the finished video within the job timeout. Add `--async` to return the Cosmos job ID
immediately, then use `cosmos jobs wait JOB_ID` to retrieve the result.
Use `cosmos jobs get JOB_ID` to inspect `poll_error` observations during or after a job.
Repeated polling errors of the same kind are recorded once. A completed video is saved even
if an optional sampling field has the wrong type. That field is null and listed in
`effective.not_reported`.

```bash
cosmos generate predict --prompt "A ball rolls across a table." --output scene.mp4
cosmos generate predict --video scene.mp4 --prompt "The ball continues rolling."
cosmos generate transfer --video scene.mp4 --control edge --resolution 256 --prompt "Change the table to marble."
```

For edge or blur, the model derives the control from the source. For WSM, add `--control-video map.mp4` to `--control wsm`.

Set `COSMOS_GENERATE_VIDEO_URL_MODE=reference` to pass HTTPS source URLs to vLLM-Omni via `video_reference`.
Use `--video-url-mode upload` (default) for client-only URLs. Local files and WSM control clips always upload.
The video actions upload a source image or video as `input_reference`.
TensorRT-LLM 1.4.0rc4 logs that field as deprecated in favor of `image_reference` and `video_reference`, though it still used an uploaded `image2video` image.

To edit a local or HTTPS image, configure an editing model and its full
`/v1/images/edits` endpoint. The action defaults to the image edits protocol.
No Cosmos3 checkpoint edits images, so the action refuses a Cosmos3 model before the request.

```bash
cosmos generate image-edit --backend openai.images.edits --endpoint "$EDIT_ENDPOINT" --model "$EDIT_MODEL" \
  --image photo.jpg --prompt "Turn the background blue." --output edited.png
cosmos generate image2video --backend openai.video.sync --endpoint "$VIDEO_ENDPOINT" --model "$VIDEO_MODEL" \
  --image edited.png --prompt "The camera moves forward." --output scene.mp4
```

To generate an image from a prompt, configure the full `/v1/images/generations` endpoint.
Select `--backend openai.images.generations` for vLLM-Omni or SGLang. TensorRT-LLM runs video
mode on that route unless the request selects its image path, so select `trtllm.images.generations`.

```bash
cosmos generate text2image --backend openai.images.generations --endpoint "$IMAGE_ENDPOINT" \
  --model "$IMAGE_MODEL" --prompt "A robot drapes a cloth over a chair." --size 832x480 --output robot.png
```

`--guidance-scale` and `--flow-shift` override the server's sampling defaults. TensorRT-LLM
takes flow shift from the checkpoint: `trtllm.images.generations` rejects `--flow-shift`, and
its video routes answer HTTP 422. Video actions also take `--extra-params`, a JSON object sent
as the `extra_params` form field for model-specific options, for example
`--extra-params '{"use_resolution_template": false}'`. Transfer adds its `resolution` and
control options; entries you pass replace them, as in `{"edge": {"control_path": ...}}`.
The nim backend rejects `--extra-params`.

`--size` takes `WIDTHxHEIGHT`, or a Cosmos3 tier: `256`, `480` or `720` for 16:9, or a tier
key such as `256_4_3` (aspects `16_9`, `1_1`, `9_16`, `4_3`, `3_4`). The OpenAI-compatible
backends send a tier as its pixels (`256` is `320x192`); any other text is refused before
the request.

Each Generate action has its own endpoint, backend and model under
`settings.generate.actions.<action>` in `config.yaml`, over `settings.generate` for all of
them; `cosmos configure` writes them. Flags and `COSMOS_GENERATE_<FIELD>` override every
action. An `api_key` there accepts `{"env": "MODEL_KEY"}` or `{"file": "/run/secrets/model-key"}`.

### Native NIM generation

Set `COSMOS_GENERATE_BACKEND=nim` and `COSMOS_GENERATE_ENDPOINT` to the deployed NIM's
`/v1` base URL or its full `/v1/infer` URL. The server selects the model. For Cosmos3 Generator
2.2.0, use `image2video`, `predict` (text or video input), or `transfer` (edge, blur or WSM).
`text2image` saves the JPEG the NIM returns; without `--size` the NIM uses its default resolution.

```bash
cosmos generate predict --backend nim --endpoint http://localhost:8000/v1/infer \
  --prompt "A ball rolls across a table." --num-frames 25 --size 320x192 --output roll.mp4
```

Video sizes accept the deployed Cosmos3 resolution keys or their exact pixel dimensions.
For transfer, select the matching tier with `--resolution` (256, 480 or 720). Sources upload as
data URLs by default. `--video-url-mode reference` passes an HTTPS source video to NIM when
the deployment allows URL inputs. Unreported settings remain null in `effective`.

[Cosmos3 Generator API](https://docs.nvidia.com/nim/cosmos/latest/api-reference.html)

## Harness skill

[`skills/cosmos/SKILL.md`](skills/cosmos/SKILL.md) is the minimal agent entry point.
Its description identifies Cosmos use cases; its body guides agents to discover
tools, parameters and guide topics as needed through the CLI. Detailed usage stays
in the plugin system.

Run `uv run --project toolkit cosmos setup --source "$PWD/toolkit"` to install a
persistent CLI and register its packaged skill with detected Codex and Claude Code
installations. Use `--host` to limit registration. No manual file copying is needed.
The harness must have the reported executable on PATH; start a new conversation
after registration. [Setup and local endpoint details](docs/agent-integration.md#one-setup-command).

## The agent interface

Discover names, inspect schemas, then invoke a command with JSON:

```bash
cosmos --describe
cosmos plugin schema --tool plugin --action search
cosmos plugin search --json '{"query":"guide"}'
cosmos plugin schema --tool guide
cosmos guide --json '{"topic":"harness"}'
```

Use a tool directly or select a named action:

```bash
cosmos guide --json '{"topic":"harness"}'
cosmos plugin list --json '{}'
```

JSON schema descriptions use an empty action key for unnamed actions and use the
action name for named commands. An alias for an unnamed action shares its schema,
saved job type, and idempotency keys.
Multi-action tools such as `generate` and `plugin` have no default execution
action and require an explicit command. Input fields become CLI options;
objects, arrays and numbers can be passed as JSON option values. `--json` replaces
input flags. Field names
in JSON and schema descriptions are Python model field names, not aliases.

Commands default to one JSON object on stdout, with a process exit code. For example,
`plugin list` with no installed plugins returns the following result (plus a `job` record):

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
plugin/action, 6 backend error, 7 capacity, 9 execution timeout, and 130 cancellation. `jobs wait --timeout`
exits 4 without cancelling work. An uncertain backend outcome is recorded as `unknown`. Errors include a stable
string `code` for finer distinctions.

## Progressive tool discovery

Use `cosmos <tool> guide` to list resource metadata. The framework provides this
subcommand separately from the tool's execution actions. Listing, reading, and
exporting guidance work without execution configuration or an external plugin import.
Use `--id` to select one resource. Its related resources appear as summaries unless
you select them individually or export the bundle. Guidance creates no jobs and sends
no inference requests.

```bash
cosmos generate guide
cosmos generate guide --action image2video
cosmos generate guide --action image2video --deployment
cosmos generate guide --id prompt-authoring
cosmos generate guide --id profile.vllm-omni.edge.image2video
cosmos generate guide --action predict --deployment
cosmos generate guide --id profile.vllm-omni.edge.text2video
cosmos generate guide --id image2video.car-driving --output-dir ./driving-example
cosmos vlm guide                       # succeeds with available: false and resources: []
```

Generate bundles optional scene/video templates, worked prompts, negative prompts
and paired reference images from the comprehensive generate-media skill. Files are
packaged in the wheel. Use `--id ID --output-dir NEW_DIRECTORY` to export the selected
resource and all files linked through `related`, including binary media. The response
lists `{id, path}` objects in `result.resource.files`. Export checks filename collisions
and validates files declared as JSON or text before creating the directory. Invalid
content or collisions return `plugin_contract` with the affected resource IDs. Export
preserves the original bytes of valid packaged files.

Prompt JSON is scene content, not a CLI request: serialize it into the `prompt`
string inside the action's input object. Discover `prompt-authoring` for the pattern.
Examples are not mandatory schemas or sampling presets. The compact
[`cosmos3-interface-generate-media`](../skills/cosmos3-interface-generate-media/SKILL.md)
skill demonstrates the progressive workflow; full deployment recipes remain separate.

### Model/backend profiles

The compact `model_backend.profiles` index lists recipe IDs and their applicability
to actions, models, engines, and adapters. Retrieve recommended inputs with `--id`.
`--deployment` reads saved configuration and identity environment overrides to report
matching profiles. It resolves no credentials, sends no requests, and never applies
profile settings to inference. An `openai.video.sync` binding alone does not identify
the serving engine.

When the endpoint includes a query string, matching leaves the engine and version
unknown because the saved server record cannot identify that route. The response omits
the query. For vLLM-Omni, a saved `/version` value may describe vLLM core, so it can
appear in the report without satisfying an Omni version constraint. Generate with the
NIM adapter uses the sole saved server model when available and ignores configured
model overrides. If there is no sole saved model, the model remains unknown.

`model_backend.deployments[].profile_match.status` is `matched` for one exact match,
`ambiguous` for multiple exact matches, and `partial` when a candidate lacks required
facts or a configured identity is invalid. `none` means no profile qualifies. Known
mismatches exclude profiles. Model aliases use explicit IDs. Saved server metadata can be stale.
Use `--check` for readiness. It leaves generation input validation to the action.
Retrieve `deployment-profiles` for exact packaged coverage, omissions and provenance.
Edge T2V has its own pinned upstream example profile, separate from I2V. Its
49-frame demo conflicts with the FP8 card's 50-150-frame guidance; that caveat
is visible in the index. The example is not locally validated or auto-applied.

Profiles declare `kind = "profile"` and `applicability` metadata. Its `models`,
`engines`, and `backends` fields list explicit identifiers. The optional `versions`
field is a PEP 440 engine-version constraint. Resource `actions` restrict applicability.
The selected profile's JSON content remains tool-owned; distinguish recommended
inputs, documented limits, and observed runtime capabilities. No adapter or model
is guessed from a route shape or arbitrary checkpoint path.

External plugins declare guidance in `cosmos-plugin.toml`, under
`[guidance.<tool>.resources.<id>]` for a tool registered in `[tools]`.

```toml
[tools]
my-tool = "my_plugin:MyTool"

[guidance.my-tool]
actions = ["read"]
identity_fields = ["endpoint", "model", "backend"]

[guidance.my-tool.resources.prompt-guide]
summary = "How to describe the task"
content = "Describe the subject, desired change and constraints."

[guidance.my-tool.resources.sample]
summary = "A packaged prompt example"
kind = "example"
actions = ["read"]
path = "assets/sample.json"
media_type = "application/json"
related = ["prompt-guide"]
```

The optional tool-level `actions` list declares valid `--action` names. A resource's
`actions` list limits where that resource appears. Omit it for guidance that applies
to the whole tool. Resource IDs use lowercase letters, digits, dots, underscores and
hyphens. In TOML, quote IDs containing dots. Include the manifest and its referenced
files in the wheel. Resource `path` values are relative to the manifest directory.

For external `--deployment` matching, `identity_fields` opts into reading string values
for `endpoint`, `model`, and `backend` from saved bindings and their environment
overrides. If the tool-level action list is omitted, discovery uses action names
from resource scopes and saved bindings. When a plugin's own `actions` setting
has the same mapping structure as per-action bindings, declare
`actions_is_setting = true` under `[guidance.<tool>]` to preserve that setting.
For a configured endpoint, saved server metadata can supply the engine
and version. For a NIM binding with no model value, a sole saved server model can
supply the model. Other missing values remain unknown.

If an external plugin currently sets `Tool.resources` in Python, move those declarations
into the manifest. A plugin without guidance metadata returns an empty index. Guidance
remains available for an installed plugin even if its execution is disabled or its
Python code fails to import.

The toolkit rejects a plugin that declares `guide` or `probe` as an execution action
with `plugin_contract`. To migrate, change an action key such as `probe` to `inspect`,
then update its CLI callers, per-action settings, and manifest `actions` lists. The
framework uses `probe` for its optional readiness probe and `--check` for configuration
readiness. A plugin can declare its own execution action named `check`.

## Single-turn model chat

Run `cosmos configure --endpoint` with the server's URL, or set `COSMOS_VLM_ENDPOINT` to
the full chat completions URL and `COSMOS_VLM_MODEL` to the served model ID. An
authenticated endpoint uses `COSMOS_VLM_API_KEY`, or a secret reference in
`settings.vlm.api_key` in `config.yaml` with the endpoint beside it in `settings.vlm.endpoint`.

`cosmos vlm --check` and `cosmos generate --check` report the status of the configured
functions, with no inference and no discovery: the endpoint, model and backend, and from the
endpoint's `/v1/models` whether it answers, accepts the API key and serves the model, and the
model's context limit (`max_model_len`) when the server gives it. The server's name and version
are the ones `cosmos configure` stored. When `config.yaml` gives generate actions settings of
their own, as configure writes them, `generate --check` checks each configured action and lists
it under `functions`. An action with neither settings of its own nor an endpoint set for the
whole tool is not configured and left out; any other whose settings do not resolve is a
blocker. `capabilities[action]` is false when the action's binding has a blocker, its model
is known not to run it, or the call refuses its backend. `cosmos generate <action> --check`
checks that action, with its setting flags, and is not ready when its model is known not to
run it or the call refuses its backend. `cosmos generate --check` is not ready when
`capabilities[action]` is false for every action it checks. An endpoint path without `/v1` is a
blocker when it is a server root, or a prefix the server lists models under, since calls post
to it as given. A check sends nothing to the function's route, so it cannot tell that the
server serves that route, and only `/v1/models` is asked whether it takes the key, with the
endpoint's query parameters as calls send them, which the URLs it reports leave out. Each `vlm`
and `generate` job records the server `cosmos configure` stored for its endpoint, with no
request: its name, version, model, whether configure bound that model, `max_model_len` and
revision, as a `server` observation (`cosmos jobs get JOB_ID`). A job on an endpoint configure
never read records none.

```bash
cosmos vlm --prompt "Describe a Newton’s cradle."
cosmos vlm --messages '[{"role":"user","content":"Describe a Newton’s cradle."}]' --timeout 300
```

For Cosmos Reasoner boxes and points, `cosmos vlm --help` includes coordinate
conventions and an example prompt. Request normalized 0–1000 coordinates on each
axis, then convert to pixels using the actual image width and height. See the
[prompt guide](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-reasoning/references/prompt-guide.md#2d-grounding-and-pointing-coordinate-conventions)
for output formats and examples. The CLI sends prompts unchanged; check predicted
locations against the image.

Tools can call `reply = await ctx.vlm.chat(prompt="Describe a Newton’s cradle.")` and
read `reply.answer`. The CLI calls `ctx.vlm.chat` with the settings resolved for
that invocation, including any `--model` and `--timeout` overrides. `COSMOS_VLM_TIMEOUT`
sets the HTTP timeout in seconds (default 120). When a backend rejects a request,
the JSON error includes the HTTP status and up to 512 characters of its message
when available.

Use `--image` or `--video` with a local path or an HTTP(S) URL. Tools can call
`await ctx.vlm.chat(video=path_or_url, prompt=question)`. `ctx.media.resolve`
reads local files in place. The request can inline up to 64 MiB of media.
HTTP(S) URLs pass through and must be reachable from the backend.

```bash
cosmos vlm --video assets/demos/mp4/physics_newton_cradle.mp4 --prompt "Which ball moves first?"
cosmos vlm --video "$VIDEO_URL" --prompt "Which ball moves first?"
# To request a sampling rate of 4 frames per second on vLLM
cosmos vlm --backend vllm --fps 4 --video assets/demos/mp4/physics_newton_cradle.mp4 --prompt "Which ball moves first?"
```

The `openai` profile uses the endpoint's default sampling rate. The `vllm` and
`cosmos_reason_nim` profiles send explicit `--fps` as `media_io_kwargs.video.fps`.
On TensorRT-LLM, configure binds a reasoner with `openai`, which refuses `--fps`. With
`--backend vllm --fps 2`, TensorRT-LLM 1.4.0rc4 accepted `media_io_kwargs.video.fps` and
answered; whether it sampled at 2 fps was not checked.
`requested_fps` records the request. Actual frame count, FPS and timestamps come
from the backend's `effective` object. Omitted values are null and named in
`effective.not_reported`. In live tests with both local and HTTPS video, neither vLLM nor
Cosmos Reasoner NIM returned these observations. On those deployments, `effective.frame_count`,
`effective.fps`, and `effective.timestamps` were all `null`.

`--max-tokens` caps the answer length. `--seed` fixes the sampling seed on backends that
honor it, such as vLLM. Without it, the same request can return a different answer; with it,
answers can still differ when the server batches concurrent requests.

Pass OpenAI function definitions with `--tools` on every turn that can request tools. Tool-only replies return `answer: null` and calls with an ID, name and JSON arguments.
Append the assistant turn and matching tool results to `--messages`; repeat the backend and sampling flags.
Only user `image_url.url` and `video_url.url` fields resolve local paths. URI support in history (including HTTP(S), `data:`, `file://`, `s3://`) depends on the backend.
The `--image` and `--video` flags reject `file://` and `s3://` with exit 2.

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

`cosmos plugin --check` loads the selected catalog the same way and reports its source as
`catalog`, with `cached_at` and the plugin names. It is not ready when the catalog cannot be
loaded, for example before the published copy exists; the blocker gives the error, and
`catalog` names the source that failed to load. A source refused as neither a path nor an
HTTPS URL is not repeated, since it can carry credentials. Each plugin action's `--check`
makes the same check, including the actions that read no catalog, such as `list`, and
`update`, which reads `--catalog` or else the catalog its plugin was installed from.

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

Use `actions = {"": Action(Input, Output, run, resume=resume)}` to give a tool
that runs directly a resume handler. Call it as `cosmos <tool> [options]`.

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

State lives under `~/.cosmos` (override with `COSMOS_HOME`). `config.yaml` contains:

```yaml
catalog: /path/to/cosmos/toolkit/catalog.json
plugins:
  guide:
    disabled: false
settings:
  vlm:
    endpoint: http://localhost:8000/v1
    model: nvidia/Cosmos3-Nano
    api_key: {env: MODEL_KEY}
    backend: vllm
  generate:
    actions:
      text2image:
        endpoint: http://localhost:8001/v1
        model: nvidia/Cosmos3-Nano
        api_key: null
        backend: openai.images.generations
servers:
  http://localhost:8000/v1:
    name: vllm
    version: 0.21.0
    model_type: null
    models:
      nvidia/Cosmos3-Nano: {max_model_len: 262144, revision: null}
```

`settings.<tool>` holds a tool's settings, and `settings.<tool>.actions.<action>` one action's
settings over them. `servers` holds what `cosmos configure` read from each server, by its
`/v1` base URL; `--help`, `--check` and job records show it. A `config.json` from an earlier
version is read while there is no `config.yaml`; the next write creates `config.yaml`, and
`config.json` is then left as it was and no longer read.

Settings precedence is invocation overrides > `COSMOS_<TOOL>_<FIELD>` >
configuration > Pydantic defaults. Declare settings using `Tool.Settings`.
Names use lowercase letters, digits and hyphens; environment names replace
hyphens with underscores. Input/settings field names must not overlap; `json`,
`human`, `help`, `check`, `probe`, `asynchronous`, `idempotency_key`
and `timeout` are reserved by the CLI. Mark credentials as Pydantic
`SecretStr`/`SecretBytes`. Secret settings have no CLI flags.
In config.yaml use a reference such as `{"env":"MODEL_KEY"}`
or `{"file":"/run/secrets/model-key"}`. A literal credential exits with status 3. A call whose
flag or `COSMOS_<TOOL>_ENDPOINT` moves the `endpoint` setting to another origin is refused while
`config.yaml` holds a secret for it; a URL setting under another name has no such check.
Typed secrets in outputs are redacted, but plugin authors must not embed credentials in plain
strings or their own stderr diagnostics.

## Development checks

```bash
uv sync --project toolkit --extra dev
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
Recovery tests exercise actual detached processes, killed runners, cancellation,
concurrent writes, retained traces and isolated harness setup. See the
[execution contract](docs/agent-integration.md#durable-calls) before writing remote tools.

Source is licensed under [OpenMDW-1.1](LICENSE), matching the monorepo.
