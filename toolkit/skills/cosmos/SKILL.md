---
name: cosmos
description: >-
  Use NVIDIA Cosmos for physical AI tasks: image/video generation, visual reasoning,
  simulation, policies and model deployment. Discover installed tools, check model
  endpoints and recover long-running jobs through the Cosmos CLI.
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos onboarding

Use the installed `cosmos` executable through the harness's process execution.
Keep arguments in argv arrays; serialize user content into one `--json` argument.

1. Run `cosmos --describe` and `cosmos <tool> --help`. Discover only the tools needed
   for the user's task; inspect `cosmos plugin schema --tool <tool>` when needed.
   Use `cosmos <tool> guide` for a compact index of optional guidance, prompt
   templates and assets; select content with `--id ID`, narrow with `--action ACTION`,
   or export a selected bundle with `--output-dir NEW_DIRECTORY`. An empty index
   means the tool has no extra resources; help and schemas remain authoritative.
   For generation, use `guide --action ACTION --deployment` to match optional
   model/backend profiles against saved bindings, then retrieve a returned ID.
   Matching is offline; profiles are recommendations, not applied defaults.
   Missing capabilities require a plugin; a recipe is not automatically a CLI tool.
2. Run `cosmos <tool> check`. Read its blockers and next actions. It also reports
   each configured function's endpoint, model, backend and server, and the model's
   reported limits and capabilities, not validation of generation inputs.
   Run `cosmos <tool> probe` only when the user has
   authorized a small inference call.
   A successful configuration check alone does not prove inference works.
3. For local model deployment, follow the selected recipe in
   https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cookbooks/cosmos3/README.md
   and read that repository's AGENTS.md and relevant setup/inference skill first.
   Check GPU memory, driver, runtime, model access and disk. Explain downloads and
   launch commands before execution; get opt-in for weights and serving. Do not
   invent image tags or GPU requirements. Hosted endpoints need no local weights.
4. Bind a running server to `vlm` and `generate` using `cosmos configure --endpoint <url>`
   (its `/v1` base URL, or one function's full route URL; `--model <id>` when it lists
   several). It reads only metadata routes and writes the functions the server serves
   to `config.yaml`; `cosmos --help` shows them. A base URL can leave actions bound to
   another server, and lists them under `skipped`; a full route URL binds the functions
   that post to that route. For other plugins, register an
   existing endpoint using `cosmos setup --no-install --endpoint <base-url>
   --model <advertised-id>` (include `/v1` in an OpenAI-compatible base URL).
   Credentials use `--api-key-env <VARIABLE>`, never literal values in arguments.
   Setup's endpoint metadata check does not send inference. The endpoint profile is
   connection metadata; install a model plugin and use its actual settings schema
   to bind that profile or set its URL/model. Never claim inference before a probe.
5. Invoke `cosmos <tool> [command] [flags]`: omitting the command invokes
   `execute` when available. `cosmos vlm --prompt ...` and
   `cosmos vlm execute --prompt ...` are equivalent. Multi-action tools without
   an `execute` action, including `generate`, need an explicit action.
   Use the selected command's `--help` for its inputs. Use `--async` for video generation
   and other long calls, and a stable `--idempotency-key` for each intended call.
   Save `job.job_id` from the JSON response and reattach using `cosmos jobs wait ID`
   or `cosmos jobs get ID`. `result` retains PR #409's ordinary tool output for sync
   calls; `job` carries durable status, results, observations and trace correlation.
6. `jobs wait --timeout` stops waiting only. `jobs cancel ID` requests cancellation;
   poll until terminal. `unknown` means the backend outcome is uncertain: inspect
   observations/request IDs and ask the user before submitting replacement work.
   Reusing an idempotency key reattaches without dispatching again. `jobs resume ID`
   works only for actions that explicitly implement resume; atomic calls cannot resume.
7. Report observed status, output file locations, and any unresolved blockers.
   Traces are under `COSMOS_HOME/traces`; they contain metadata, not user media or
   prompts. Optional NeMo Relay export uses `COSMOS_RELAY_CONFIG` and the traces extra.

Keep onboarding small: per-tool help and schemas are authoritative. Optional
`cosmos guide execute` provides general recipe links; never require it for tool discovery.

When chaining `generate image-edit` and `generate image2video`, select the editing and video deployments with their respective `--endpoint`, `--backend` and `--model` settings, or configure each: every generate action keeps its own settings in `config.yaml`. Use the saved edited image as the next action’s `--image`.

For Cosmos3 video generation on native NIM, use `--backend nim` and pass the full
`/v1/infer` URL to `--endpoint`. The deployment selects the checkpoint.

For `generate text2image`, use `--backend openai.images.generations` on vLLM-Omni or SGLang,
`trtllm.images.generations` on TensorRT-LLM, or `nim` with the `/v1/infer` URL.
