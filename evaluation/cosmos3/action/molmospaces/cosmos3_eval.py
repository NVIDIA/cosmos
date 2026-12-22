# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3 MS-v1 configuration for the MolmoSpaces JSON evaluator."""

import os

from molmo_spaces.configs.policy_configs import BasePolicyConfig
from molmo_spaces.configs.robot_configs import FrankaRobotConfig
from molmo_spaces.evaluation.configs.evaluation_configs import JsonBenchmarkEvalConfig
from molmo_spaces.policy.base_policy import PolicyFactory
from molmo_spaces.utils.function_utils import make_lenient
from pydantic import Field


class Cosmos3PolicyConfig(BasePolicyConfig):
    remote_host: str = os.environ.get(
        "COSMOS3_POLICY_URL",
        "ws://127.0.0.1:8000",
    )
    remote_port: int | None = None
    open_loop_horizon: int = 32
    connect_retries: int = int(os.environ.get("COSMOS3_CONNECT_RETRIES", "5"))
    max_retries: int = int(os.environ.get("COSMOS3_MAX_RETRIES", "5"))
    image_resolution: str = "640x360"
    history_length: int = 1
    action_space: str = "jointpos"
    grasping_threshold: float = 0.5
    gripper_closed_position: float = 0.824033

    camera_names: list[str] = Field(
        default_factory=lambda: ["wrist_camera", "exo_camera_1", "exo_camera_2"]
    )
    wrist_camera_name: str = "wrist_camera"
    left_camera_name: str = "exo_camera_1"
    right_camera_name: str = "exo_camera_2"

    policy_cls: type = None
    policy_factory: PolicyFactory | None = None
    policy_type: str = "learned"

    def model_post_init(self, context, /) -> None:
        """Set policy_cls after initialization to avoid circular imports."""
        super().model_post_init(context)
        if self.policy_cls is None:
            from cosmos3_policy import Cosmos3Policy

            self.policy_cls = Cosmos3Policy
            self.policy_factory = make_lenient(Cosmos3Policy)


class Cosmos3PolicyEvalConfig(JsonBenchmarkEvalConfig):
    robot_config: FrankaRobotConfig = FrankaRobotConfig()
    policy_config: Cosmos3PolicyConfig = Cosmos3PolicyConfig()
    policy_dt_ms: float = 66.0
    end_on_success: bool = True

    def model_post_init(self, context, /):
        super().model_post_init(context)
        self.robot_config.action_noise_config.enabled = False
