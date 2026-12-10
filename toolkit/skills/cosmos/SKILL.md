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
   Missing capabilities require a plugin; a recipe is not automatically a CLI tool.
2. Run `cosmos <tool> --check`. Read its blockers and next actions. Run
   `cosmos <tool> --probe` only when the user has authorized a small inference call.
   Setup uses check only by default; `cosmos setup --probe` authorizes probes on
   every installed tool. Review any permissions reported with `applied: false` and
   apply those scoped media/network grants through the harness/provider policy.
   A successful configuration check alone does not prove inference works.
3. For local model deployment, follow the selected recipe in
   https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cookbooks/cosmos3/README.md
   and read that repository's AGENTS.md and relevant setup/inference skill first.
   Check GPU memory, driver, runtime, model access and disk. Explain downloads and
   launch commands before execution; get opt-in for weights and serving. Do not
   invent image tags or GPU requirements. Hosted endpoints need no local weights.
4. Run the first task with the selected plugin. Use `--async` for video generation
   and other long calls, and a stable `--idempotency-key` for each intended call.
   Save `job.job_id` from the JSON response and reattach using `cosmos jobs wait ID`
   or `cosmos jobs get ID`. `result` is the tool output for synchronous
   calls; `job` carries durable status, results, observations and trace correlation.
5. `jobs wait --timeout` stops waiting only. `jobs cancel ID` requests cancellation;
   poll until terminal. `unknown` means the backend outcome is uncertain: inspect
   observations/request IDs and ask the user before submitting replacement work.
   Reusing an idempotency key reattaches without dispatching again. Atomic calls
   cannot resume; workflow-level resume is deferred to the workflow implementation.
6. Report observed status, output file locations, and any unresolved blockers.
   Tracing is optional: install a `cosmos_toolkit.exporters` plugin to export metadata.
   The separate `cosmos-traces` plugin uses `COSMOS_RELAY_CONFIG`; core writes no
   trace files when no exporter is installed.

Keep onboarding small: per-tool help and schemas are authoritative. Optional
`cosmos guide` provides general recipe links; never require it for tool discovery.
