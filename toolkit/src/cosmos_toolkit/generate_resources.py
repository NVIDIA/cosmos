# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Generate-owned discovery metadata; content is read only after resource selection."""

from .contracts import Resource
from .generate_profiles import PROFILES

PACKAGE = "cosmos_toolkit"
ROOT = "assets/generate"
VIDEO = ("predict", "image2video", "transfer")
PROMPT_NOTES = (
    "An example, not a required schema or a replacement for the user's requested scene.",
    "Serialize this JSON object into the prompt string; it is not the CLI input object.",
    "Select resolution and sampling through tool inputs, not fields inside the scene description.",
)


def packaged(
    summary: str,
    path: str,
    *,
    kind: str = "guide",
    actions: tuple[str, ...] = (),
    media_type: str = "text/markdown",
    related: tuple[str, ...] = (),
    notes: tuple[str, ...] = (),
) -> Resource:
    return Resource(
        summary=summary,
        kind=kind,
        actions=actions,
        package=PACKAGE,
        path=f"{ROOT}/{path}",
        media_type=media_type,
        related=related,
        notes=notes,
    )


RESOURCES = {
    "overview": packaged("Choose a generate action and the next discovery step", "overview.md"),
    "prompt-authoring": packaged(
        "Adapt scene descriptions and serialize prompt JSON correctly", "prompt-authoring.md"
    ),
    "deployment-profiles": packaged(
        "Optional model/engine/adapter profiles: coverage, provenance and limitations",
        "deployment-profiles.md",
        actions=("predict", "image2video", "text2image"),
    ),
    "text2image.guide": packaged(
        "Text-to-image workflow and backend caveats",
        "text2image.md",
        actions=("text2image",),
        related=("scene.template", "text2image.robot-draping"),
    ),
    "video.guide": packaged(
        "Text-to-video, image-to-video and continuation workflow",
        "video.md",
        actions=("predict", "image2video"),
        related=("video.template", "video.negative"),
    ),
    "transfer.guide": Resource(
        summary="Describe the target appearance while preserving source motion",
        actions=("transfer",),
        content=(
            "Supply your source video and describe the desired target scene. Keep camera and "
            "motion descriptions consistent with the source. Use --control edge, blur or wsm; "
            "wsm requires --control-video. Discover the action's schema for exact constraints. "
            "No transfer source video is bundled here. Backend-specific control support differs; "
            "inspect --check and do not infer support from an example. Prompt templates are "
            "optional authoring aids, not inference presets."
        ),
        related=("video.template", "video.negative"),
    ),
    "image-edit.guide": Resource(
        summary="Describe an edit and what should remain unchanged",
        actions=("image-edit",),
        content=(
            "Supply your image and a direct edit instruction: what to change and what to "
            "preserve (identity, geometry, lighting or background). Use an image-edit deployment; "
            "Cosmos3 checkpoints do not support this action. Do not reuse a generator binding "
            "merely because it exposes an image route. Inspect image-edit --help, its schema "
            "and --check before invoking it."
        ),
    ),
    "scene.template": Resource(
        summary="Minimal editable scene-description JSON; fields are suggestions, not requirements",
        kind="template",
        actions=("text2image", *VIDEO),
        media_type="application/json",
        content={
            "subjects": [
                {"description": "<subject and appearance>", "pose": "<pose or interaction>"}
            ],
            "background_setting": "<environment and spatial relationships>",
            "lighting": {"conditions": "<lighting>"},
            "cinematography": {"framing": "<framing>", "camera_angle": "<viewpoint>"},
            "style_medium": "<visual style>",
        },
        notes=PROMPT_NOTES,
    ),
    "video.template": Resource(
        summary="Editable temporal prompt with action and camera motion",
        kind="template",
        actions=VIDEO,
        media_type="application/json",
        content={
            "subjects": [{"description": "<subject and initial state>"}],
            "background_setting": "<environment>",
            "actions": "<physical action, progression and intended final state>",
            "cinematography": {
                "framing": "<framing>",
                "camera_movement": "<camera motion, or a static camera>",
            },
            "lighting": {"conditions": "<consistent lighting>"},
        },
        notes=PROMPT_NOTES,
    ),
    "text2image.robot-draping": packaged(
        "Worked scene: a robotic arm drapes fabric on a mannequin",
        "prompts/robot_draping.json",
        kind="example",
        actions=("text2image",),
        media_type="application/json",
        related=("prompt-authoring",),
        notes=PROMPT_NOTES,
    ),
    "predict.robot-kitchen": packaged(
        "Worked text-to-video scene: a robot in a kitchen",
        "prompts/robot_kitchen.json",
        kind="example",
        actions=("predict",),
        media_type="application/json",
        related=("video.negative", "prompt-authoring"),
        notes=PROMPT_NOTES,
    ),
    "image2video.car-driving": packaged(
        "Driving prompt paired with its reference image; Nano/Super example",
        "prompts/car_driving.json",
        kind="example",
        actions=("image2video",),
        media_type="application/json",
        related=("image.car-driving", "video.negative", "prompt-authoring"),
        notes=(*PROMPT_NOTES, "For Edge, inspect image2video.car-driving-edge instead."),
    ),
    "image2video.car-driving-edge": packaged(
        "Edge-specific driving prompt paired with its reference image",
        "prompts/car_driving_edge.json",
        kind="example",
        actions=("image2video",),
        media_type="application/json",
        related=("image.car-driving", "video.negative", "prompt-authoring"),
        notes=PROMPT_NOTES,
    ),
    "image2video.humanoid-robot": packaged(
        "Humanoid robot prompt paired with its reference image",
        "prompts/humanoid_robot.json",
        kind="example",
        actions=("image2video",),
        media_type="application/json",
        related=("image.humanoid-robot", "video.negative", "prompt-authoring"),
        notes=PROMPT_NOTES,
    ),
    "video.negative": packaged(
        "Optional structured negative prompt for video; adapt rather than applying blindly",
        "prompts/negative.json",
        kind="negative-prompt",
        actions=VIDEO,
        media_type="application/json",
        notes=(
            "Serialize the object into the negative_prompt string.",
            "The original text-to-video and image-to-video negative prompt assets are identical.",
        ),
    ),
    "image.car-driving": packaged(
        "Reference image matching the driving prompts",
        "images/car_driving.jpg",
        kind="media",
        actions=("image2video",),
        media_type="image/jpeg",
    ),
    "image.humanoid-robot": packaged(
        "Reference image matching the humanoid robot prompt",
        "images/humanoid_robot.jpg",
        kind="media",
        actions=("image2video",),
        media_type="image/jpeg",
    ),
    **PROFILES,
}
