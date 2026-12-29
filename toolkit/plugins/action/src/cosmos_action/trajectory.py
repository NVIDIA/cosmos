# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Validate prepared action sequences and build forward-dynamics prompts."""

import json
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import Field, TypeAdapter, ValidationError, field_validator

from cosmos_toolkit import Empty, ToolkitError

Domain = Literal[
    "umi",
    "bridge_orig_lerobot",
    "robomind-ur",
    "fractal",
    "robomind-franka",
    "robomind-franka-dual",
    "camera_pose",
    "hand_pose",
    "agibotworld",
]
View = Literal["ego_view", "wrist_view", "third_person_view", "concat_view"]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Trajectory = list[list[Number]]
_TRAJECTORY = TypeAdapter(Trajectory)


class ActionLayout(NamedTuple):
    """Shape of one prepared action chunk, independent of the recording rate."""

    steps: int
    action_dim: int

    def validate(self, rows, *, chain=False) -> Trajectory:
        if chain and (not isinstance(rows, list) or len(rows) < self.steps):
            raise ValueError(f"Chaining needs at least {self.steps} action rows")
        if not chain and (not isinstance(rows, list) or len(rows) != self.steps):
            raise ValueError(f"Expected {self.steps} action rows")
        for i, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != self.action_dim:
                raise ValueError(f"Expected {self.action_dim} values in action row {i}")
        try:
            return _TRAJECTORY.validate_python(rows)
        except ValidationError as exc:
            row, column = exc.errors(include_input=False)[0]["loc"]
            raise ValueError(f"Expected a finite number at actions[{row}][{column}]") from exc


POSE = ("pos_x", "pos_y", "pos_z", *(f"rot_{i}" for i in range(6)))
ARM = (*POSE, "gripper")


def named(prefix, columns):
    return tuple(f"{prefix}_{name}" for name in columns)


FINGERTIPS = tuple(
    f"{finger}_{axis}"
    for finger in ("thumb", "index", "middle", "ring", "little")
    for axis in "xyz"
)


class DomainConfig(NamedTuple):
    layout: ActionLayout
    default_fps: int
    image_size: int

    gripper: str = ""
    stats: str = ""
    views: tuple[View, ...] = ("ego_view", "wrist_view")
    columns: tuple[str, ...] = ARM
    translation: str = "End-effector delta in the previous pose frame, in metres"
    normalization: str = ""
    top_view: str = ""
    default_prompt: str = "A robot manipulates an object."

    def describe(self) -> dict:
        """Document units before normalization and the order of the prepared values."""

        return {
            **self.layout._asdict(),
            "default_fps": self.default_fps,
            "image_size": self.image_size,
            "default_view": self.views[0],
            "views": list(self.views),
            "columns": list(self.columns),
            "translation": self.translation,
            "rotation": "Relative rotation, first two matrix columns in order (unitless rot6d)",
            **({"gripper": self.gripper} if self.gripper else {}),
            "normalization": self.normalization
            or (
                f"Use {self.stats} once per column. Quantiles q01 and q99 map linearly to "
                "-1 and 1 without clipping. Submit unitless normalized values."
            ),
            "rate": "One row per frame interval. Set fps to the prepared rate in Hz.",
        }


# See the Framework domain registry and the hand loader for the prepared widths.
# https://github.com/NVIDIA/cosmos-framework/blob/de91a58ba61eaf70d8d6ea5889c4b1ca6cc42a84/cosmos_framework/datasets/generator/action/utils/domain_utils.py#L64-L95
# Each request predicts one chunk. Dataset skills handle resampling and normalization.
DOMAINS: dict[Domain, DomainConfig] = {
    # The UMI mouse recipe sets the chunk length, frame rate and image size.
    # skills/cosmos3-inference-action-forward-dynamics/references/vllm-omni.md:1010
    "umi": DomainConfig(
        ActionLayout(steps=16, action_dim=10),
        default_fps=20,
        image_size=256,
        gripper="Right gripper width in metres from the next observation (row t+1)",
        stats="umi_lerobot_stats.json (first ten columns)",
    ),
    # Match the frame rate and image height of the bundled Bridge recording.
    # skills/cosmos3-inference-action/assets/bridge_lerobot_example/meta/info.json:44
    "bridge_orig_lerobot": DomainConfig(
        ActionLayout(steps=16, action_dim=10),
        default_fps=5,
        image_size=480,
        gripper="Unitless gripper command from the current action (row t, index 6)",
        stats="bridge_orig_lerobot_stats.json",
    ),
    "robomind-ur": DomainConfig(
        ActionLayout(steps=16, action_dim=10),
        default_fps=10,
        image_size=480,
        gripper="One minus the current UR joint command at index 6 (unitless)",
        stats="robomind_ur_stats.json",
        views=("third_person_view",),
    ),
    "fractal": DomainConfig(
        ActionLayout(steps=16, action_dim=10),
        default_fps=3,
        image_size=480,
        gripper="Unitless gripper command from the current action (row t, index 6)",
        stats="fractal_lerobot_stats.json",
        views=("ego_view",),
    ),
    "robomind-franka": DomainConfig(
        ActionLayout(steps=16, action_dim=10),
        default_fps=10,
        image_size=480,
        gripper="One minus the current joint command at index 7 (unitless)",
        stats="robomind_franka_stats.json",
        views=("concat_view",),
        top_view="single-arm Franka robot from above",
    ),
    "robomind-franka-dual": DomainConfig(
        ActionLayout(steps=16, action_dim=20),
        default_fps=10,
        image_size=480,
        gripper="One minus the current joint command at index 7 (left) or 15 (right), unitless",
        stats="robomind_franka_dual_stats.json",
        views=("concat_view",),
        columns=named("left", ARM) + named("right", ARM),
        top_view="dual-arm Franka robot from the front",
    ),
    # The camera recipe in references/diffusers.md uses 60 relative poses.
    "camera_pose": DomainConfig(
        ActionLayout(steps=60, action_dim=9),
        default_fps=30,
        image_size=480,
        views=("ego_view",),
        default_prompt="The camera moves through the scene.",
        columns=POSE,
        translation="Camera delta in the previous OpenCV camera frame, in metres",
        normalization="Use the prepared backward_framewise camera poses unchanged.",
    ),
    # HumanHandPoseLeRobotDataset includes the moving camera and both hands.
    "hand_pose": DomainConfig(
        ActionLayout(steps=16, action_dim=57),
        default_fps=15,
        image_size=480,
        views=("ego_view",),
        default_prompt="Human hands move in the scene.",
        columns=(
            named("camera", POSE)
            + named("right_wrist", POSE)
            + named("right", FINGERTIPS)
            + named("left_wrist", POSE)
            + named("left", FINGERTIPS)
        ),
        translation=(
            "Camera and wrist deltas in their previous frames, in metres. "
            "Fingertips are positions in the corresponding next wrist frame, in metres."
        ),
        normalization="Apply human_hand_pose_lerobot_stats.json once, then clamp to [-1, 1].",
    ),
    "agibotworld": DomainConfig(
        ActionLayout(steps=16, action_dim=29),
        default_fps=10,
        image_size=480,
        views=("concat_view", "ego_view"),
        columns=named("head", POSE) + named("right", ARM) + named("left", ARM),
        translation="Head camera and wrist deltas in their previous frames, in metres",
        gripper="Right then left gripper open fraction at the next observation (unitless)",
        stats="agibotworld_beta_lerobot_stats.json",
    ),
}


def layouts():
    return {name: config.describe() for name, config in DOMAINS.items()}


def _default_prompt(data: dict) -> str:
    # Pydantic 2.11 calls default factories even when an earlier field failed validation.
    if "domain" not in data:
        raise ToolkitError("invalid_input", "Choose a supported domain", 2)
    return DOMAINS[data["domain"]].default_prompt


class ForwardInput(Empty):
    domain: Domain = Field(description="Action domain for the prepared sequence")
    image: str = Field(min_length=1, description="Starting image, local path or HTTP(S) URL")
    output: Path | None = Field(None, description="Destination MP4")
    chain: bool = Field(
        False,
        strict=True,
        description="Allow multiple sequential model calls for a long trajectory",
    )
    generated_only: bool = Field(
        False,
        strict=True,
        description="Omit the initial conditioning frame from the MP4. Requires the video plugin.",
    )
    actions: Path | Trajectory = Field(
        description="Prepared rows or a JSON file. Use the selected domain's column order.",
        json_schema_extra={"x-domain-layouts": layouts()},
    )
    prompt: str = Field(
        default_factory=_default_prompt,
        min_length=1,
        description="Task description. Defaults to a generic description for the selected domain",
    )
    fps: int | None = Field(
        None, gt=0, strict=True, description="Prepared action rate in Hz. See --check for defaults"
    )
    view: View | None = Field(
        None,
        validate_default=True,
        description="Camera layout. Defaults to the selected domain's default_view.",
    )
    seed: int | None = Field(None, strict=True, description="Sampling seed")
    num_inference_steps: int = Field(
        30, gt=0, strict=True, description="Diffusion steps (default 30)"
    )

    @field_validator("view")
    @classmethod
    def check_view(cls, value, info):
        if "domain" in info.data:
            domain = info.data["domain"]
            if value is None:
                return DOMAINS[domain].views[0]
            if value not in DOMAINS[domain].views:
                raise ValueError(f"Unsupported camera view for {domain}")
        return value

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value):
        if not value.strip():
            raise ValueError("Expected a nonblank prompt")
        return value

    @field_validator("actions", mode="plain", json_schema_input_type=Path | Trajectory)
    @classmethod
    def load_actions(cls, value, info):
        if "domain" not in info.data:
            raise ValueError("Choose a supported domain")
        # Resolve the file at submission. The job stores the values even for a detached run.
        if isinstance(value, str | Path):
            try:
                path = Path(value).expanduser()
                output = info.data.get("output")
                if output and output.expanduser().resolve() == path.resolve():
                    raise ToolkitError(
                        "invalid_input", "Use different files for actions and output", 2
                    )
                if not path.is_file():
                    raise OSError
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RuntimeError, OverflowError) as exc:
                raise ToolkitError(
                    "invalid_input", "Expected a readable actions JSON file", 2
                ) from exc
        try:
            return DOMAINS[info.data["domain"]].layout.validate(
                value, chain=info.data.get("chain", False)
            )
        except ValueError as exc:
            raise ToolkitError("invalid_input", str(exc), 2) from exc


def caption(inputs: ForwardInput, width: int, height: int, fps: int) -> str:
    """Match the structured vLLM-Omni caption in the forward dynamics cookbook."""
    prompt = inputs.prompt.strip()
    if not prompt.endswith((".", "!", "?")):
        prompt += "."
    # Use the Framework templates and specify the camera placement for overhead UR video.
    # https://github.com/NVIDIA/cosmos-framework/blob/de91a58ba61eaf70d8d6ea5889c4b1ca6cc42a84/cosmos_framework/datasets/generator/action/utils/viewpoint_utils.py#L34-L40
    config = DOMAINS[inputs.domain]
    framing = {
        "ego_view": "This video is captured from a first-person perspective looking at the scene.",
        "wrist_view": "This video is captured from a wrist-mounted camera.",
        "third_person_view": (
            "This video is captured from a single overhead third-person camera "
            "looking down at the robot and work surface."
        ),
        "concat_view": (
            "This video contains concatenated views from multiple camera perspectives. "
            f"The top row shows a third-person perspective looking towards the {config.top_view}. "
            "The bottom-left view looks at the scene from the left side, "
            "and the bottom-right view looks at the scene from the right side."
        ),
    }
    if inputs.domain == "agibotworld":
        framing["concat_view"] = (
            "The head camera looks down at the workspace in the top row. "
            "The bottom row shows the left and right wrist cameras, respectively."
        )
    ratios = {"1,1": 1, "4,3": 4 / 3, "3,4": 3 / 4, "16,9": 16 / 9, "9,16": 9 / 16}
    # Include the starting frame. Use the same precision for both caption fields.
    duration = f"{(config.layout.steps + 1) / fps:.2f}s"
    return json.dumps(
        {
            "cinematography": {"framing": framing[inputs.view]},
            "actions": [{"time": f"0.00-{duration}", "description": prompt}],
            "duration": duration,
            "fps": float(fps),
            "resolution": {"H": height, "W": width},
            "aspect_ratio": min(ratios, key=lambda r: abs(width / height - ratios[r])),
        }
    )
