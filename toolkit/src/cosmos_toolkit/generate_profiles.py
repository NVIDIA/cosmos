# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Static, opt-in recipe data, never inference defaults or compatibility checks."""

from typing import Any

from .contracts import Applicability, Resource

REFERENCES = "skills/cosmos3-inference-generate-media/references"
NANO_SUPER = (
    "Cosmos3-Nano",
    "nvidia/Cosmos3-Nano",
    "Cosmos3-Super",
    "nvidia/Cosmos3-Super",
)
# vllm-omni.md § 2 explicitly serves published FP8 checkpoints under base model aliases.
VLLM_NANO_SUPER = (*NANO_SUPER, "nvidia/Cosmos3-Nano-FP8", "nvidia/Cosmos3-Super-FP8")
EDGE = ("Cosmos3-Edge", "nvidia/Cosmos3-Edge")
VLLM_EDGE = (*EDGE, "nvidia/Cosmos3-Edge-FP8")
VLLM_EDGE_T2V_SOURCE = (
    "https://github.com/vllm-project/vllm-omni/blob/4f62d6809d8082040aa79d18c8d44f3bab3e833b"
)
VIDEO_MODES = {"predict": "text2video", "image2video": "image2video"}
IMAGE_MODES = {"text2image": "text2image"}
SAMPLER = {"num_inference_steps": 35, "guidance_scale": 6.0, "flow_shift": 10.0}
VIDEO_SHAPE = {"size": "1280x720", "num_frames": 189, "fps": 24, "seed": 0}
VIDEO_OPTIONS = {
    "use_resolution_template": False,
    "use_duration_template": False,
    "guardrails": True,
}
VIDEO_SEQUENCE_LENGTH_CAVEAT = (
    "The reference sends max_sequence_length=4096. Video inputs have no top-level field "
    "for it. The CLI can send it in extra_params. Confirm that the deployed backend "
    "accepts and honors it."
)
IMAGE_ADAPTER_CAVEAT = (
    "The toolkit image input has no extra_args/extra_params field. The reference image "
    "helper disables resolution templates and enables guardrails with engine-specific "
    "options; these options cannot be reproduced by this profile. Check server policy "
    "and effective image shape; do not add unsupported keys to the toolkit input."
)
RECIPE_ONLY = (
    "Optional documented recipe, not runtime defaults, hard limits, or a validated input object.",
    "Offline model/engine/adapter matching is not proof of inference compatibility.",
    "Check server settings/readiness separately; --check does not validate proposed inputs.",
)


def _profile(
    summary: str,
    *,
    models: tuple[str, ...],
    engine: str,
    backend: str,
    modes: dict[str, str],
    inputs: dict[str, Any],
    evidence: tuple[str, ...],
    caveats: tuple[str, ...] = (),
    omit_inputs: tuple[str, ...] = (),
    status: str = "documented-recipe",
) -> Resource:
    """Keep the discovery index small; detailed settings appear only on selection."""
    return Resource(
        summary=summary,
        kind="profile",
        actions=tuple(modes),
        applicability=Applicability(models=models, engines=(engine,), backends=(backend,)),
        media_type="application/json",
        content={
            "schema_version": 1,
            "status": status,
            "modes": modes,
            "recommended_inputs": inputs,
            "required_inputs": {
                action: ["prompt", "image"] if action == "image2video" else ["prompt"]
                for action in modes
            },
            "omit_inputs": list(omit_inputs),
            "sources": list(evidence),
            "caveats": [*RECIPE_ONLY, *caveats],
        },
        related=("deployment-profiles",),
    )


PROFILES = {
    "profile.vllm-omni.nano-super.video": _profile(
        "Nano/Super text-to-video and image-to-video recipe on vLLM-Omni",
        models=VLLM_NANO_SUPER,
        engine="vllm-omni",
        backend="openai.video.sync",
        modes=VIDEO_MODES,
        inputs={**VIDEO_SHAPE, **SAMPLER, "extra_params": dict(VIDEO_OPTIONS)},
        evidence=(
            f"{REFERENCES}/payloads.md §§ 6.1, 7, 8.1, 9.2",
            f"{REFERENCES}/vllm-omni.md §§ 2 (FP8), 6 and Use-case table",
        ),
        caveats=(
            "predict here means text-to-video with no source video, not continuation.",
            "FP8 aliases are documented checkpoint substitutions, not per-device validation. "
            "Custom served names and locally quantized checkpoints are not inferred.",
            "No audio-generation controls are represented by this toolkit profile.",
        ),
        omit_inputs=("video",),
    ),
    "profile.vllm-omni.nano-super.text2image": _profile(
        "Nano/Super text-to-image recipe on vLLM-Omni",
        models=VLLM_NANO_SUPER,
        engine="vllm-omni",
        backend="openai.images.generations",
        modes=IMAGE_MODES,
        inputs={"size": "1280x720", "seed": 0, **SAMPLER},
        evidence=(
            f"{REFERENCES}/payloads.md §§ 6.1, 7, 8.1",
            f"{REFERENCES}/vllm-omni.md §§ 2 (FP8), 6 (build_vllm_image_body), Use-case table",
        ),
        caveats=(
            IMAGE_ADAPTER_CAVEAT,
            "This is the notebook's rectangular image recipe, not a universal T2I shape.",
            "FP8 substitutions still require runtime validation on the deployed GPU.",
        ),
        omit_inputs=("fps", "num_frames"),
    ),
    "profile.vllm-omni.edge.text2video": _profile(
        "Edge text-to-video upstream 49-frame demo; outside FP8 card's 50-150-frame guidance",
        models=VLLM_EDGE,
        engine="vllm-omni",
        backend="openai.video.sync",
        modes={"predict": "text2video"},
        inputs={
            "size": "832x480",
            "num_frames": 49,
            "fps": 24,
            "num_inference_steps": 35,
            "guidance_scale": 5.0,
            "flow_shift": 3.0,
            "seed": 42,
            "extra_params": {"max_sequence_length": 4096},
        },
        evidence=(
            f"{VLLM_EDGE_T2V_SOURCE}/recipes/cosmos3/Cosmos3-Edge.md "
            "(explicit base Edge T2V demo, 49 frames)",
            f"{VLLM_EDGE_T2V_SOURCE}/examples/offline_inference/text_to_video/text_to_video.py "
            "(_MODEL_PRESETS['cosmos3_edge'], preset selection and seed default)",
            f"{VLLM_EDGE_T2V_SOURCE}/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py "
            "(Edge T2V implementation and fallback defaults)",
            "https://huggingface.co/nvidia/Cosmos3-Edge-FP8/blob/"
            "9a55df1413b0ca2a95cc5175476fd3dee64a3d67/README.md "
            "(documented envelope and FP8 T2V benchmark; benchmark sampler not disclosed)",
        ),
        caveats=(
            "Documented upstream example, not locally validated or automatically applied.",
            "predict here means text-to-video without a source video, not continuation or I2V.",
            "49 frames is the explicit upstream demo, not a universal recommendation. "
            "It conflicts with the FP8 card's documented 50-150-frame envelope; the upstream "
            "preset instead defaults to 189 frames. Preserve this disagreement, not a hard "
            "server limit or a silently blended recipe.",
            "The explicit example names base Cosmos3-Edge. NVIDIA separately reports FP8 T2V "
            "benchmarks using vLLM-Omni without the full benchmark sampler. FP8 alias matching "
            "does not validate this exact sampler on that checkpoint.",
            "This T2V sampler is 35 steps, guidance 5, shift 3. The skill's I2V sampler is "
            "20/5/8 and the FP8 card's I2V request is 20/6/12. Do not substitute either.",
            "At 24 fps, the 49-frame demo is about two seconds. Adapt scene timing; changes "
            "to frame count or sampling are adaptations, not the published demo unchanged.",
            "max_sequence_length is sent via extra_params. The upstream demo disables "
            "guardrails; this profile leaves guardrails and template options unset to retain "
            "server policy, rather than claiming exact reproduction of those options.",
            "Sources pin vLLM-Omni revision 4f62d6809; no engine version range is asserted. "
            "The vLLM core /version value is not the vLLM-Omni package version.",
        ),
        omit_inputs=("video",),
        status="documented-upstream-example",
    ),
    "profile.vllm-omni.edge.image2video": _profile(
        "Edge image-to-video recipe on vLLM-Omni, including published FP8 aliases",
        models=VLLM_EDGE,
        engine="vllm-omni",
        backend="openai.video.sync",
        modes={"image2video": "image2video"},
        inputs={
            "size": "832x480",
            "num_frames": 121,
            "fps": 24,
            "num_inference_steps": 20,
            "guidance_scale": 5.0,
            "flow_shift": 8.0,
            "seed": 0,
            "extra_params": dict(VIDEO_OPTIONS),
        },
        evidence=(
            f"{REFERENCES}/payloads.md §§ 7, 8.2 (i2v_edge_noaudio)",
            f"{REFERENCES}/vllm-omni.md §§ 2 (Edge and FP8), 6 and Edge use-case row",
            "https://huggingface.co/nvidia/Cosmos3-Edge-FP8/blob/main/README.md "
            "(Input/Output and vLLM-Omni image-to-video example; distinct sampler)",
        ),
        caveats=(
            "I2V only: this sampler is not verified Edge text-to-video or continuation guidance.",
            "The model card documents a 256p/480p, 12–30 fps, 50–150 frame video envelope; "
            "this is documentation, not a server-enforced range or exhaustive supported sizes.",
            "The skill recipe above uses guidance 5 and shift 8. The FP8 model-card I2V "
            "example instead uses 20 steps, guidance 6 and shift 12 (same 832x480/121/24 "
            "shape); its benchmark uses 35 steps. Do not blend these as a validated sampler.",
            VIDEO_SEQUENCE_LENGTH_CAVEAT,
            "FP8 alias matching does not guarantee exact request reproduction.",
            "Use an Edge-specific scene such as image2video.car-driving-edge; Edge has no audio.",
        ),
    ),
    "profile.sglang.nano-super.video": _profile(
        "Nano/Super text-to-video and image-to-video recipe on SGLang",
        models=NANO_SUPER,
        engine="sglang",
        backend="openai.video.async",
        modes=VIDEO_MODES,
        inputs={**VIDEO_SHAPE, **SAMPLER, "extra_params": dict(VIDEO_OPTIONS)},
        evidence=(
            f"{REFERENCES}/payloads.md §§ 6.1, 7, 8.1",
            f"{REFERENCES}/sglang.md § 6.2 and Use cases",
        ),
        caveats=(
            "The reference posts to /v1/videos and polls the returned job; do not bind the "
            "synchronous adapter merely because both are OpenAI-style video APIs.",
            VIDEO_SEQUENCE_LENGTH_CAVEAT,
            "predict here excludes source-video continuation. Audio controls are not included.",
        ),
        omit_inputs=("video",),
    ),
    "profile.sglang.nano-super.text2image": _profile(
        "Nano/Super text-to-image recipe on SGLang",
        models=NANO_SUPER,
        engine="sglang",
        backend="openai.images.generations",
        modes=IMAGE_MODES,
        inputs={"size": "1280x720", "seed": 0, "max_sequence_length": 4096, **SAMPLER},
        evidence=(
            f"{REFERENCES}/payloads.md §§ 6.1, 7, 8.1",
            f"{REFERENCES}/sglang.md § 6.2 (build_sglang_image_body) and Use cases",
        ),
        caveats=(IMAGE_ADAPTER_CAVEAT,),
        omit_inputs=("fps", "num_frames"),
    ),
    "profile.sglang.super-4step.image2video": _profile(
        "Super Image2Video four-step student recipe on SGLang",
        models=(
            "Cosmos3-Distil",
            "Cosmos3-Super-Image2Video-4Step",
            "nvidia/Cosmos3-Super-Image2Video-4Step",
        ),
        engine="sglang",
        backend="openai.video.async",
        modes={"image2video": "image2video"},
        inputs={**VIDEO_SHAPE, "extra_params": dict(VIDEO_OPTIONS)},
        evidence=(
            f"{REFERENCES}/payloads.md §§ 5, 8.3, 9.2 (SGLang removes sampler fields)",
            f"{REFERENCES}/sglang.md § 2 (Cosmos3-Distil launch), § 6.2, Use cases",
        ),
        caveats=(
            "The documented Cosmos3-Distil launch loads the Image2Video student. This does "
            "not establish text-to-image support for that alias.",
            "Leave steps, guidance and shift unset: the reference removes all three for "
            "Distil. Do not transfer the base model's sampler or fabricate guidance=1.",
            VIDEO_SEQUENCE_LENGTH_CAVEAT,
        ),
        omit_inputs=("num_inference_steps", "guidance_scale", "flow_shift"),
    ),
    "profile.trtllm.nano-super.text2image": _profile(
        "Nano/Super native text-to-image recipe on TensorRT-LLM",
        models=NANO_SUPER,
        engine="trtllm",
        backend="trtllm.images.generations",
        modes=IMAGE_MODES,
        inputs={
            "size": "1280x720",
            "num_inference_steps": 35,
            "guidance_scale": 6.0,
            "max_sequence_length": 4096,
            "seed": 0,
        },
        evidence=(
            f"{REFERENCES}/payloads.md §§ 6.1, 6.3, 7",
            f"{REFERENCES}/trt-llm.md § 6 (build_trtllm_image_body) and Use-case table",
        ),
        caveats=(
            "Requires the toolkit TensorRT-LLM image adapter, which sets output_type=image "
            "and disables resolution/duration/system-prompt templates. The server must "
            "include the Cosmos3 VisualGen schema; no engine version range is asserted.",
            "Flow shift comes from the checkpoint schedule and is not a request field.",
        ),
        omit_inputs=("flow_shift", "fps", "num_frames"),
    ),
    "profile.trtllm.edge.text2image": _profile(
        "Edge native text-to-image example for TensorRT-LLM VisualGen",
        models=EDGE,
        engine="trtllm",
        backend="trtllm.images.generations",
        modes=IMAGE_MODES,
        inputs={
            "size": "640x640",
            "num_inference_steps": 50,
            "guidance_scale": 4.0,
            "max_sequence_length": 4096,
            "seed": 0,
        },
        evidence=(
            f"{REFERENCES}/payloads.md §§ 6.1 (EDGE_T2I_SAMPLING), 8.2",
            f"{REFERENCES}/trt-llm.md Edge: Text to Image (native image mode)",
        ),
        caveats=(
            "The model reference lists Edge text-to-image as unsupported. The TensorRT-LLM "
            "recipe documents a native VisualGen image request. Confirm support on the "
            "target deployment before using this example.",
            "640x640 is this TensorRT-LLM native image recipe, not an Edge video shape or "
            "a cross-engine model envelope. Do not transfer it to vLLM-Omni predict.",
            "Requires the TensorRT-LLM image adapter's output_type=image; generic image "
            "bindings can select the wrong mode. Do not reuse video negative prompts.",
            "No Edge FP8 substitution or engine version range is asserted for this recipe.",
        ),
        omit_inputs=("flow_shift", "fps", "num_frames"),
    ),
}
