<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Video generation and continuation

Use `predict` for text-to-video; adding the action's `video` input requests
continuation. Use `image2video` for a reference image and a prompt. There is no
`generate text2video` action in the toolkit.

Retrieve `video.template` for an editable temporal scene, or choose a populated
example from the action's discovery index. Driving examples distinguish Edge
from Nano/Super; a humanoid robot example is also available. Export an
image-to-video example to get the matching reference image and optional negative
prompt together.

Adapt descriptions to the requested subject and source image. Serialize
structured prompts and negative prompts into their respective string fields;
see `prompt-authoring`. Do not claim audio control from an audio-themed scene:
the toolkit currently has no explicit audio-generation input.

Inspect the action schema for fps, frame count, output size and sampling
options; backend support differs. Do not inherit a notebook's fixed sampler
settings or assume the server honored a requested size or frame count.

For optional settings recipes, use
`cosmos generate discover --action ACTION --deployment` (replace `ACTION` with
`predict` or `image2video`). It resolves saved deployments/configuration offline,
without live requests. Inspect `model_backend` profile summaries and
deployments/matching details, then retrieve a matching `profile.*` ID using
`cosmos generate discover --id ID`. Read `deployment-profiles` for coverage,
provenance and omissions. Profiles are static opt-in input fragments, not
runtime defaults or compatibility proof. Plain `discover --action ACTION`
still needs no configuration.

Edge's vLLM-Omni profile is **I2V only**: do not relabel its sampler as verified
Edge T2V, or apply Nano/Super's 720p/189-frame recipe to Edge. The Edge FP8 model
card documents 256p/480p, 12–30 fps and 50–150 frames as a model envelope, not a
server-enforced range; see `deployment-profiles` for provenance and the distinct
skill/card samplers. Edge `predict` is not covered by that I2V profile: label any
sampler choice as unverified rather than presenting it as a documented T2V recipe.
An absent profile alone is not a reason to refuse an otherwise authorized request;
actual mode support can be established by inspecting its result. Do not derive
execution size or duration from embedded scene fields.

Run the selected action's `--check` for settings/readiness, **not validation of
your proposed input object**. Profile matching does not prove inference support.
For authorized long-running inference,
use `--async`, retain `job.job_id`, and inspect `cosmos jobs wait ID` or
`cosmos jobs get ID`. Inspect the saved result and reported effective settings;
configuration readiness alone is not an inference result.
