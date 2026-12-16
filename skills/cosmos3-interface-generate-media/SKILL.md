---
name: cosmos3-interface-generate-media
description: >-
  Use the installed Cosmos CLI to generate images or video, animate an image,
  continue video, transfer a video's appearance, or edit an image. Retrieve
  action-specific guidance, prompt templates and paired example assets with guide
  instead of loading full serving recipes. For local server deployment or
  in-process inference, use the comprehensive cosmos3-inference-generate-media skill.
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Generate media through the Cosmos CLI

1. Run `cosmos --describe`, then `cosmos generate --help`.
   If the installed tool is missing, use the toolkit onboarding instructions;
   do not invent commands or silently switch to a serving recipe.
2. Run `cosmos generate guide`. Retrieve `--id overview` if the action is
   unclear, then narrow with `--action ACTION`. Use `text2image` for images,
   `predict` for text-to-video or video continuation, `image2video` for animation,
   `transfer` for source-controlled video, and `image-edit` for editing.
   Use `guide --action ACTION --deployment` to match optional model/backend
   profiles to saved bindings; when available, retrieve an applicable profile ID
   before choosing sampling settings. Unknown or unmatched metadata does not mean
   unsupported.
3. Retrieve only relevant resources with `cosmos generate guide --id ID`.
   Prefer a small template; read a worked example only when useful. Export an
   example and its companion files with `--id ID --output-dir NEW_DIRECTORY`.
   Adapt examples to the user's task; never treat example scenes or sampler
   settings as requirements.
4. Inspect `cosmos generate ACTION --help` and, when needed,
   `cosmos plugin schema --tool generate --action ACTION`.
   Structured prompt assets are serialized into the `prompt` string, not used as
   the entire CLI input. Read `guide --id prompt-authoring` for the exact pattern.
   Pass an exported reference image's path as `image`.
5. Run `cosmos generate ACTION --check`. Follow blockers; bind an existing
   server with `cosmos configure --endpoint URL` when appropriate. Discovery is
   offline, and a check validates readiness, not the proposed inputs or inference.
   Local deployment, model
   downloads, audio-specific workflows and unsupported backends belong to the
   comprehensive inference skill, not invented CLI options.
6. Invoke the authorized task using the action's schema. Use argv arrays and
   serialize user inputs into one `--json` argument. For long calls use `--async`,
   retain `job.job_id`, and inspect `cosmos jobs wait ID` or `cosmos jobs get ID`.
   An uncertain backend outcome is not permission to resubmit.
7. Report observed results, output paths, effective settings and unresolved
   limitations. Discovery examples and successful configuration checks are not
   generated artifacts.

Other tools expose the same `cosmos TOOL guide` interface. An empty index
means no extra guidance or assets are bundled; use that tool's help and schema
instead of guessing resource IDs.

Commands may be omitted when a tool has a default `execute` command. Generate
has no default execution action, so choose one of its named actions explicitly.
