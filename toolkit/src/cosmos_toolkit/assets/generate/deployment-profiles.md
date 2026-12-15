<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Optional deployment profiles

Profiles are static recipe data owned by `generate`, not automatically applied
defaults, input validation rules, or a statement that inference will succeed.
The serving engine (for example `vllm-omni`) and toolkit API adapter (for example
`openai.video.sync`) are different identifiers. An OpenAI-compatible route alone
does not identify the engine or establish model support.

## Select, inspect, then adapt

1. `cosmos generate discover --action image2video` browses the ordinary offline
   resource index without requiring configuration.
2. Optionally use
   `cosmos generate discover --action image2video --deployment` to resolve saved
   deployment/configuration metadata **offline**, without endpoint discovery,
   health checks or inference. Inspect `model_backend`, its profile summaries,
   and the deployments/matching information. Missing saved metadata or an
   unmatched alias is not evidence that the model cannot run.
3. Retrieve an ID returned by that index, for example
   `cosmos generate discover --id profile.vllm-omni.edge.image2video`.
   Read `resource.content`, especially its sources and caveats.
4. Treat `recommended_inputs` as an optional starting fragment for the toolkit
   action input, not as a complete request. Supply the action's `required_inputs`
   (your own prompt and, for I2V, image), respect `omit_inputs`, and use the
   action schema for types. `modes` says which use of each action is covered.
   Do not pass the whole resource/content object as `--json`.
5. `cosmos generate ACTION --check` checks configured settings and readiness,
   **not your proposed input object**. A matching profile and a successful check
   are not inference proof. Only an authorized request and inspection of its
   result/effective settings can establish the observed behavior.

Matching uses exact explicit model IDs/aliases, saved engine name and toolkit
adapter, not fuzzy model-family names. An arbitrary local checkpoint path or
custom served alias is not automatically equivalent. No profile asserts an
engine version range: the references do not establish reliable PEP 440 ranges.
Changing a proposed input does not change the saved deployment.

## Exact packaged coverage

These eight profiles group only documented aliases with the same recipe:

| Profile ID | Serving engine / adapter | Model and mode |
| --- | --- | --- |
| `profile.vllm-omni.nano-super.video` | `vllm-omni` / `openai.video.sync` | Nano/Super T2V and I2V |
| `profile.vllm-omni.nano-super.text2image` | `vllm-omni` / `openai.images.generations` | Nano/Super T2I |
| `profile.vllm-omni.edge.image2video` | `vllm-omni` / `openai.video.sync` | Edge I2V only |
| `profile.sglang.nano-super.video` | `sglang` / `openai.video.async` | Nano/Super T2V and I2V |
| `profile.sglang.nano-super.text2image` | `sglang` / `openai.images.generations` | Nano/Super T2I |
| `profile.sglang.super-4step.image2video` | `sglang` / `openai.video.async` | Super Image2Video four-step student |
| `profile.trtllm.nano-super.text2image` | `trtllm` / `trtllm.images.generations` | Nano/Super native T2I |
| `profile.trtllm.edge.text2image` | `trtllm` / `trtllm.images.generations` | Edge native T2I, engine-specific shape |

All base model groups include their documented short names and `nvidia/` IDs.
The vLLM groups additionally include published `nvidia/Cosmos3-Nano-FP8`,
`nvidia/Cosmos3-Super-FP8`, or `nvidia/Cosmos3-Edge-FP8`, as appropriate: the
reference explicitly substitutes these checkpoints while keeping the base served
aliases. This is documented substitution, not validation of every device or
quantization policy. The SGLang student additionally includes `Cosmos3-Distil`,
whose documented launch loads `nvidia/Cosmos3-Super-Image2Video-4Step`; that alias
does not establish T2I support.

`predict` in the grouped video profiles covers **text-to-video without `video`**,
not continuation. Audio controls are not represented. T2I profiles contain no
video frame/fps inputs. The generic image input cannot express the reference
helpers' engine-specific `extra_args`/`extra_params`; read the selected profile's
warning about server policy and effective output shape.

## Edge: shape guidance is not a verified T2V sampler

There is deliberately **no Edge `predict` profile**. The skill's vLLM-Omni Edge
example is I2V. Do not relabel its sampler as verified T2V or copy the Nano/Super
720p, 189-frame recipe onto Edge. A model card describing T2V capability does
not establish support for that mode on the currently configured server.

The [Cosmos3-Edge-FP8 model card](https://huggingface.co/nvidia/Cosmos3-Edge-FP8/blob/main/README.md)
documents a video envelope of **256p/480p, 12–30 fps, 50–150 frames**. These are
documented model values, **not server-enforced ranges**, exhaustive pixel sizes,
or proof of Edge T2V compatibility through any adapter. The packaged vLLM I2V
recipe uses the skill's explicit `832x480` mapping. Do not mechanically turn a
resolution tier into pixels or infer a supported shape from scene text.

The skill's Edge I2V sampler (20 steps, guidance 5, shift 8) and the FP8 card's
I2V request (20 steps, guidance 6, shift 12) are different recipes; its benchmark
also uses 35 steps. The profile retains the skill recipe and names the difference,
not a new blended default. Neither source verifies a vLLM Edge T2V sampler.
For a requested Edge T2V task, distinguish documented shape cautions from any
unverified sampler choices. A mode-specific recipe can improve a proposal, but
its absence alone must not block prompt composition or an otherwise authorized
inference attempt. Inspect an authorized result to establish observed behavior;
do not claim compatibility or transfer the I2V sampler as validated T2V guidance.
The separate TensorRT-LLM Edge T2I recipe's `640x640` native image shape is not
an Edge video recommendation or a model-wide envelope.

## Deliberate omissions

- No in-process Cosmos Framework or Diffusers launch recipes are runnable toolkit
  profiles. No downloads, server launches, config changes or guardrail disabling
  are performed by discovery.
- No vLLM-Omni four-step sampler is published here: its use-case rows name both
  students, but the shared helper inherits the base 35-step/CFG/shift table.
  That does not establish a trustworthy distilled sampler. Do not replace it
  with invented values or reuse it merely because the checkpoint name matches.
- TensorRT-LLM distilled recipes use `/v1/videos/generations`; the documented
  T2I image-route fallback also requires leaving `use_system_prompt` unset.
  The toolkit's TensorRT-LLM image adapter currently forces it false. These are
  not exact compatible requests, so neither distilled case is advertised here.
- SGLang's T2I `Cosmos3-Distil` row is omitted because its documented launch is
  the I2V student. SGLang Edge settings are omitted rather than endorsing the
  shared 189-frame recipe as within the card's documented video envelope.
- TensorRT-LLM video is not advertised as a generic OpenAI video profile:
  its native helpers have different request options and I2V uses
  `image_reference`, whereas the toolkit sends `input_reference`.
- No NIM, continuation, transfer, image-edit, audio, arbitrary local FP8 export,
  or other model profiles are included. Their absence is not a support verdict;
  consult their action contracts and deployment-specific references.

## Provenance and field translation

The static data was distilled from the comprehensive
`skills/cosmos3-inference-generate-media/references/` files: `payloads.md`
(model IDs, sampling, dimensions and use-case overrides), `vllm-omni.md`,
`sglang.md`, `trt-llm.md`, and `distilled-trt-llm.md`. These are source provenance,
not installed-resource dependencies. The vLLM reference traces its notebook
launch/FP8 updates to Cosmos Framework main `7738e9e` (#329). The separately
linked public Edge FP8 model card supplies the documented envelope and the
explicitly distinguished I2V request/benchmark, not toolkit validation.

Original `num_steps`, `guidance`, `shift` become toolkit
`num_inference_steps`, `guidance_scale`, `flow_shift`. `resolution` plus
`aspect_ratio` is translated by the source's dimension table to **width x height**
`size` (not height x width); `num_frames`, `fps`, and `seed` retain their names.
TensorRT-LLM image recipes omit `flow_shift`; the SGLang four-step student omits
all three sampler controls. A scene's embedded resolution or duration is
descriptive text, never an instruction to copy it into execution settings.

Retrieve examples or profiles individually by ID. Profiles link only to this
small guide; the guide has no automatic related-resource export of the catalog.
