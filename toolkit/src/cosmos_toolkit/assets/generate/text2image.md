<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Text to image

1. Inspect `cosmos generate text2image --help` and its JSON schema.
2. Retrieve `scene.template` for a small authoring scaffold, or
   `text2image.robot-draping` for a fully populated scene description.
3. Adapt the scene and serialize it into the `prompt` string as described in
   `prompt-authoring`. Plain text also works.
4. Check the configured action with `cosmos generate text2image --check`.
5. Invoke the action with the user's prompt and desired output path.

Use the configured backend: `openai.images.generations` for compatible image
servers, `trtllm.images.generations` for the TensorRT-LLM image path, or `nim`.
The TensorRT-LLM adapter selects image output on a route also used for video;
do not substitute the generic adapter. It does not accept `flow_shift`.

The NIM deployment chooses the model and does not accept `max_sequence_length`.
Do not infer model support merely from an advertised route. No image-generation
request, model download or endpoint lookup happens during discovery.

For optional model/engine/adapter-qualified settings, use
`cosmos generate discover --action text2image --deployment`. This resolves saved
deployment/configuration metadata offline without live requests; inspect
`model_backend` profile summaries and deployments/matching information, then
retrieve a matching ID with `--id ID`. See `deployment-profiles` for exact
coverage and limitations, including missing engine-specific controls in the
generic image input and deliberately omitted distilled recipes. Profiles are
static recommendations, not defaults or proof of inference support. `--check`
checks settings/readiness, not a proposed input object. Plain resource discovery
continues to work without configuration.
