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

These nine profiles expose source-qualified recipes and explicit model aliases:

| Profile ID | Serving engine / adapter | Model and mode |
| --- | --- | --- |
| `profile.vllm-omni.nano-super.video` | `vllm-omni` / `openai.video.sync` | Nano/Super T2V and I2V |
| `profile.vllm-omni.nano-super.text2image` | `vllm-omni` / `openai.images.generations` | Nano/Super T2I |
| `profile.vllm-omni.edge.text2video` | `vllm-omni` / `openai.video.sync` | Edge T2V upstream 49-frame demo; conflicts with FP8 card's 50-150-frame guidance |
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
quantization policy. The separate Edge T2V example names base Edge; the FP8 card
reports T2V benchmarks on vLLM-Omni but does not disclose their full sampler.
Matching the FP8 alias does not verify this example's exact settings on FP8.
The SGLang student additionally includes `Cosmos3-Distil`,
whose documented launch loads `nvidia/Cosmos3-Super-Image2Video-4Step`; that alias
does not establish T2I support.

`predict` in the grouped video profiles covers **text-to-video without `video`**,
not continuation. Audio controls are not represented. T2I profiles contain no
video frame/fps inputs. The generic image input cannot express the reference
helpers' engine-specific `extra_args`/`extra_params`; read the selected profile's
warning about server policy and effective output shape.

## Edge: separate T2V and I2V recipes

For text-to-video, retrieve `profile.vllm-omni.edge.text2video`. Unlike the
migrated skill's I2V-only example, the
[upstream Edge recipe](https://github.com/vllm-project/vllm-omni/blob/4f62d6809d8082040aa79d18c8d44f3bab3e833b/recipes/cosmos3/Cosmos3-Edge.md)
explicitly runs T2V. Its demo overrides the frame count to **49**, while its
T2V entry point supplies **832x480, 35 steps, guidance 5, shift 3, 24 fps,
seed 42**. `max_sequence_length=4096` is sent through `extra_params`. The
profile's status is `documented-upstream-example`, **not locally validated**.
It leaves guardrails and template options unset to retain server policy rather
than copying the upstream demo's guardrail disabling.

There is a source conflict: the
[pinned Cosmos3-Edge-FP8 model card](https://huggingface.co/nvidia/Cosmos3-Edge-FP8/blob/9a55df1413b0ca2a95cc5175476fd3dee64a3d67/README.md)
documents **256p/480p, 12-30 fps, 50-150 frames**, but the upstream T2V demo
requests **49 frames** and its preset defaults to **189**. The compact profile
summary surfaces the 49-versus-50-150 disagreement. These are documented values,
not universal server-enforced limits or exhaustive supported sizes. Do not
silently reconcile them into a supposedly verified recipe.

The card reports a PAIBench-G T2V FP8 score of 76.58 and attributes FP8 quality
results to vLLM-Omni. That supports provider-reported FP8 T2V capability, not
verification of this exact sampler or your running instance. The explicit
upstream demo names base Edge. At 24 fps its 49-frame clip is about two seconds;
retime prompts accordingly. Changing frames or sampler values is an adaptation,
not reproduction of the published demo.

The separate `profile.vllm-omni.edge.image2video` retains the skill's
**121 frames, 20 steps, guidance 5, shift 8**. The FP8 card's I2V request instead
uses **20 steps, guidance 6, shift 12**; its I2V performance benchmark uses 35
steps. Do not blend any of these with the T2V recipe or transfer Nano/Super's
720p settings to Edge.

Use `predict` **without `video`** for this T2V profile, not continuation.
A matched profile is guidance, not input validation or inference proof. Inspect
an authorized result to establish observed behavior. Missing profiles must not
block prompt composition or an otherwise authorized request. The TensorRT-LLM
Edge T2I recipe's `640x640` image shape is not an Edge video recommendation.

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

Most static data was distilled from the comprehensive
`skills/cosmos3-inference-generate-media/references/` files: `payloads.md`
(model IDs, sampling, dimensions and use-case overrides), `vllm-omni.md`,
`sglang.md`, `trt-llm.md`, and `distilled-trt-llm.md`. These are source provenance,
not installed-resource dependencies. The vLLM reference traces its notebook
launch/FP8 updates to Cosmos Framework main `7738e9e` (#329). The separately
linked public Edge FP8 model card supplies the documented envelope and the
explicitly distinguished I2V request/benchmark, not toolkit validation.
The separate Edge T2V profile pins the serving backend's own recipe, T2V entry
point and pipeline at `4f62d6809d8082040aa79d18c8d44f3bab3e833b`, plus the FP8
card at `9a55df1413b0ca2a95cc5175476fd3dee64a3d67`. These are provenance pins,
not engine-version constraints. A vLLM core `/version` value does not identify
the installed vLLM-Omni package revision.

Original `num_steps`, `guidance`, `shift` become toolkit
`num_inference_steps`, `guidance_scale`, `flow_shift`. `resolution` plus
`aspect_ratio` is translated by the source's dimension table to **width x height**
`size` (not height x width); `num_frames`, `fps`, and `seed` retain their names.
TensorRT-LLM image recipes omit `flow_shift`; the SGLang four-step student omits
all three sampler controls. A scene's embedded resolution or duration is
descriptive text, never an instruction to copy it into execution settings.

Retrieve examples or profiles individually by ID. Profiles link only to this
small guide; the guide has no automatic related-resource export of the catalog.
