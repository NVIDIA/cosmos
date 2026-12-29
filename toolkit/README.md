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
override it for one call. Environment variables such as `COSMOS_<TOOL>_ENDPOINT` apply
to every call. For a URL containing a gateway credential, use `config.yaml` or
`COSMOS_<TOOL>_ENDPOINT`. Both `--check` and job submission reject credentials in
`--endpoint` before contacting the server. Routing options such as `tenant` and
`api-version` are allowed. No check compares a backend with the routes the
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

## Predict video from actions

The optional `action` plugin predicts video from a starting image and a prepared action sequence.
It requires toolkit 0.1.3 or later in the 0.1 series to save the model settings
at submission and read reported actions from the completed job. It uses the `generate image2video` server and credentials. The plugin
selects the asynchronous `/v1/videos` route even if `configure` chose the synchronous
route for Generate. It leaves the saved configuration unchanged.

The UMI and Bridge examples have been tested with Cosmos3-Nano and Cosmos3-Edge
on vLLM-Omni. The other examples target Cosmos3-Nano. Use the model ID or alias
served by your deployment. `cosmos action --check` verifies that the server lists the
configured model. To verify forward dynamics support, run a prediction and check
the action report and the video.

From the repository root, activate the toolkit environment and substitute your server
URL below. When switching servers, use the full `/v1/videos` route. Configuring
only the base URL can preserve an older image2video binding for a custom model alias.

```bash
source toolkit/.venv/bin/activate
cosmos plugin install --name action
cosmos configure --endpoint http://localhost:8001/v1/videos
cosmos action --check
```

Before submitting images or actions, confirm the `endpoint` and `model` in the check
result. The check makes no inference request. Running `cosmos action --probe` or
`cosmos setup` submits one small test prediction with a synthetic image, then removes
the temporary files. The probe creates no local job record. If the server reports
different actions, the probe fails. If it omits the report or the report is malformed,
the probe warns that it could not verify the submitted values. In that case,
`ready: true` only confirms that the endpoint returned a video.

`capabilities.local_layouts` and the input schema's `x-domain-layouts` on `actions` describe
the formats the plugin accepts. They list column order, units, normalization and default
frame rate. `capabilities.server_domains` and `capabilities.forward-dynamics` are `null`
when support is unknown. A model ID or alias in `/v1/models` cannot establish which
action domains the server accepts. If the model cannot generate video from an image,
the check reports an empty domain list and `false`.

UMI uses
the next observation's gripper width. Bridge uses the current action's gripper command.
Supply a JSON file or pass the array in the `actions` field of `--json`. Each row represents
one step and must contain only finite numbers. The plugin checks the shape and values
before submission.

The bundled UMI mouse example has two chunks of 16 steps with 10 values per step.
This command runs the first chunk with its matching starting image.

```bash
assets=skills/cosmos3-inference-action/assets
work=$(mktemp -d)
python -c 'import json,sys; print(json.dumps(json.load(sys.stdin)[:16]))' \
  < "$assets/actions/umi.json" > "$work/actions.json"
cosmos action forward-dynamics --domain umi --image "$assets/images/umi.png" \
  --actions "$work/actions.json" --prompt "mouse arrangement" --seed 0 \
  --output "$work/umi.mp4"
```

| Prepared input | `--domain` | Default frame rate | Default camera | `extra_params.image_size` |
|---|---|---|---|---|
| UMI mouse | `umi` | 20 Hz | `ego_view` | 256 |
| Bridge LeRobot | `bridge_orig_lerobot` | 5 Hz | `ego_view` | 480 |
| RoboMIND UR | `robomind-ur` | 10 Hz | `third_person_view` | 480 |
| Fractal | `fractal` | 3 Hz | `ego_view` | 480 |
| RoboMIND Franka | `robomind-franka` | 10 Hz | `concat_view` | 480 |
| RoboMIND dual Franka | `robomind-franka-dual` | 10 Hz | `concat_view` | 480 |
| Camera poses | `camera_pose` | 30 Hz | `ego_view` | 480 |
| Human hands | `hand_pose` | 15 Hz | `ego_view` | 480 |
| AgiBotWorld Beta | `agibotworld` | 10 Hz | `concat_view` | 480 |

Camera chunks contain 60 relative poses with 9 values each. All other chunks
have 16 steps. Dual Franka uses the base model's 20 values per step
(left arm, then right arm). Single-arm robots use 10. For both Franka domains,
pass a single composite image with the main camera above the left and right views.
Human hands use 57 values per step. Start with the camera pose delta, then
the right wrist and fingertips, then the left wrist and fingertips.
AgiBotWorld uses 29 values per step. Put the head camera first, followed by
the right and left wrists with their grippers. Its composite image shows the
head camera above the left and right wrist views.

Use the [forward dynamics recipe](../skills/cosmos3-inference-action-forward-dynamics/SKILL.md)
to prepare model inputs. Align the starting image and actions in time, apply the
dataset's normalization once if needed and set the domain explicitly. For a 60 Hz UMI wrist
recording prepared at its original rate, add `--fps 60 --view wrist_view`.
Changing `--fps` does not resample actions. The plugin sets `extra_params.image_size`
from the domain preset and sends the starting image's actual width and height in `size`.

The plugin sends the domain and numeric array as `extra_params.domain_name`
and `extra_params.action`. The model receives a separate text description.
If you omit `--prompt`, camera trajectories default to camera motion and hand trajectories
to hand movement. Supply the recorded task for a more specific description. An omitted
`--view` and its explicit default identify the same request when retrying with an idempotency key.

By default expect one predicted frame per action plus the starting image. For example, a
16-step Bridge clip at 5 fps has 17 frames and plays for 3.40 s. Its final frame
starts at 3.20 s. Compare `submitted_actions` with
`reported_actions` in the result. A missing or malformed action report gives
`null`. A matching report confirms the values reached the server. Check the
video separately to judge whether the predicted motion completes the task.

### Longer action sequences

By default the command accepts exactly one chunk. Pass `--chain` only when you want
one model request per chunk, rounded up. Install the optional `video` plugin
with frame I/O v1 and system FFmpeg 4.4+ with PNG and MPEG-4 support.
Check `capabilities.chain` before use. The plugin tests the codecs again at the
requested rate before submitting the first request. Single predictions work
without the video plugin or FFmpeg when keeping the starting frame.

#### Install Video for this checkout

The catalog on this branch does not yet include Video. From the repository root with
Toolkit 0.1.3 and Action installed in `toolkit/.venv`, install the tested Video revision
from [PR #418](https://github.com/NVIDIA/cosmos/pull/418) in the same environment.
These commands leave the current branch unchanged.

```bash
source toolkit/.venv/bin/activate
video_rev=24fcac4070724ef210bd62aff74ae0ebcffd1da0
video_src=$(mktemp -d)
git fetch --no-tags https://github.com/NVIDIA/cosmos.git "$video_rev"
git archive "$video_rev" toolkit/plugins/video | tar -x -C "$video_src"
uv pip install --python toolkit/.venv/bin/python "$video_src/toolkit/plugins/video"
cosmos action --check
```

With FFmpeg and ffprobe on PATH, confirm that `capabilities.chain` and
`capabilities.video_validation` are both true before running AgiBotWorld.

#### Keep only predicted frames

Pass `--generated-only` to exclude the first conditioning frame as well as
the reconstructed inputs at each join. This option uses the video plugin
even for a single chunk. With `--chain --generated-only`, the AgiBotWorld
example yields 64 frames at 10 fps from four 16-step requests. Each
individual request still returns 17 frames, including its conditioning frame.

The bundled UMI sequence has 32 actions. This command saves all 32 predicted frames.

```bash
cosmos action forward-dynamics --domain umi --image "$assets/images/umi.png" \
  --actions "$assets/actions/umi.json" --prompt "mouse arrangement" --seed 0 \
  --chain --generated-only --output "$work/long.mp4"
```

By default, `--chain` keeps the starting frame. For example, 28 actions produce 29 frames.
The first call uses actions 0–15. To fill the second window, the plugin starts from
predicted frame 12 and uses actions 12–27. It keeps frames 0–12 of the first clip and
1–16 of the second. No padding or later recorded images are used.

For multiple calls, `chunks` lists each zero-based action offset, backend request ID,
model, effective settings and action report. The local MP4 has no single request ID
or backend settings. A missing report or disagreement in the overlap makes the combined
`reported_actions` null. The job records each backend ID even if a later call fails.
Use `--async` and set `--timeout` for the entire sequence. Retrying the whole command
can repeat completed requests.

### Check the saved video

For automatic checks, install the optional `video` plugin with frame I/O v1 in
the same environment and put ffprobe 4.4 or later on PATH. Run `cosmos action --check`.
When `capabilities.video_validation` is true, Action inspects each downloaded clip
and the final MP4. Without the plugin or ffprobe, predictions still work and
`observed` stays null.

| Result field | What to check |
|---|---|
| `effective` | Settings reported by the server. Missing values stay null. |
| `observed` | Decoded frame count, average fps and resolution of the saved file. |
| `warnings` | Differences from the request or server report, or a failed inspection. |

For a chained run, inspect `chunks` for the individual results. The top-level
`observed` describes the joined file. A warning preserves the video and does
not trigger another model call. A clip with the wrong frame count cannot seed a
reliable join, so chaining stops in that case. Inspect the motion separately.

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

Invoke each tool directly. For a multi-action tool, include the action name:

```bash
cosmos guide --json '{"topic":"harness"}'
cosmos plugin list --json '{}'
```

For a tool with one command, omit the action from the CLI. In JSON schema
descriptions, its action key is the empty string. Input fields become CLI options;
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
tool references, toolkit version range, and manifest SHA-256 digest. It includes the agent
guide and the optional Action plugin.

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
uv run --project toolkit --with-editable ./toolkit/plugins/action --with-editable ./toolkit \
  pytest -q toolkit/plugins/action/tests
# With the video plugin source and FFmpeg installed, require real media checks.
COSMOS_TEST_VIDEO=1 uv run --project toolkit --with-editable ./toolkit/plugins/action \
  --with-editable ./toolkit/plugins/video --with-editable ./toolkit \
  pytest -q toolkit/plugins/action/tests
(cd toolkit && uv build)
uv build toolkit/plugins/action --out-dir toolkit/dist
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
