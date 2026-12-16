# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Validate prepared action sequences and build forward-dynamics prompts."""

import json
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import Field, TypeAdapter, ValidationError, field_validator

from cosmos_toolkit import Empty, ToolkitError

Domain = Literal["umi", "bridge_orig_lerobot"]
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


class DomainConfig(NamedTuple):
    layout: ActionLayout
    default_fps: int
    image_size: int

    def describe(self) -> dict[str, int]:
        return {
            **self.layout._asdict(),
            "default_fps": self.default_fps,
            "image_size": self.image_size,
        }


# Prepared action widths follow Cosmos Framework's EMBODIMENT_TO_RAW_ACTION_DIM.
# https://github.com/NVIDIA/cosmos-framework/blob/a2e0cc187de14e87418a10a668f20044ae32555d/cosmos_framework/data/generator/action/utils/domain_utils.py#L64-L69
# Each request predicts one chunk. Dataset skills handle resampling and normalization.
DOMAINS: dict[Domain, DomainConfig] = {
    # The UMI mouse recipe sets the chunk length, frame rate and image size.
    # skills/cosmos3-inference-action-forward-dynamics/references/vllm-omni.md:1010
    "umi": DomainConfig(ActionLayout(steps=16, action_dim=10), default_fps=20, image_size=256),
    # Match the frame rate and image height of the bundled Bridge recording.
    # skills/cosmos3-inference-action/assets/bridge_lerobot_example/meta/info.json:44
    "bridge_orig_lerobot": DomainConfig(
        ActionLayout(steps=16, action_dim=10), default_fps=5, image_size=480
    ),
}


class ForwardInput(Empty):
    domain: Domain = Field(description="Action domain for the prepared sequence")
    image: str = Field(min_length=1, description="Starting image, local path or HTTP(S) URL")
    output: Path | None = Field(None, description="Destination MP4")
    chain: bool = Field(
        False,
        strict=True,
        description="Allow multiple sequential model calls for a long trajectory",
    )
    actions: Path | Trajectory = Field(
        description="JSON file with one row per step. See --check for the domain layout"
    )
    prompt: str = Field(
        "A robot manipulates an object.", min_length=1, description="Task description"
    )
    fps: int | None = Field(
        None, gt=0, strict=True, description="Prepared action rate in Hz. See --check for defaults"
    )
    view: Literal["ego_view", "wrist_view"] = Field(
        "ego_view", description="ego_view or wrist_view"
    )
    seed: int | None = Field(None, strict=True, description="Sampling seed")
    num_inference_steps: int = Field(
        30, gt=0, strict=True, description="Diffusion steps (default 30)"
    )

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
    # Use Cosmos Framework's DEFAULT_VIEWPOINT_TEMPLATES for the two supported views.
    # https://github.com/NVIDIA/cosmos-framework/blob/a2e0cc187de14e87418a10a668f20044ae32555d/cosmos_framework/data/generator/action/utils/viewpoint_utils.py#L32-L35
    framing = {
        "ego_view": "This video is captured from a first-person perspective looking at the scene.",
        "wrist_view": "This video is captured from a wrist-mounted camera.",
    }
    ratios = {"1,1": 1, "4,3": 4 / 3, "3,4": 3 / 4, "16,9": 16 / 9, "9,16": 9 / 16}
    # Include the starting frame. Use the same precision for both caption fields.
    duration = f"{(DOMAINS[inputs.domain].layout.steps + 1) / fps:.2f}s"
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
