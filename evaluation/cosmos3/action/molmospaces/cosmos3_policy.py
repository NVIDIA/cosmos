# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import collections
import logging
import os
import time

import numpy as np
from cosmos3_websocket_client import Cosmos3WebsocketClient
from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
from molmo_spaces.policy.base_policy import InferencePolicy, StatefulPolicy
from molmo_spaces.policy.learned_policy.utils import resize_with_pad

log = logging.getLogger(__name__)


class Cosmos3Policy(InferencePolicy, StatefulPolicy):
    """MolmoSpaces adapter for the COSMOS3 action websocket policy."""

    _HISTORY_KEYS = ("joint_position", "gripper_position", "eef_pos", "eef_quat")

    def __init__(self, exp_config: MlSpacesExpConfig) -> None:
        super().__init__(exp_config)
        policy_config = exp_config.policy_config
        self.remote_host = policy_config.remote_host
        self.remote_port = policy_config.remote_port
        self.open_loop_horizon = policy_config.open_loop_horizon
        self.connect_retries = policy_config.connect_retries
        self.max_retries = policy_config.max_retries
        self.history_length = max(1, policy_config.history_length)
        self.action_space = policy_config.action_space
        self.grasping_threshold = policy_config.grasping_threshold
        self.gripper_closed_position = policy_config.gripper_closed_position
        self.camera_names = policy_config.camera_names
        self.wrist_camera_name = policy_config.wrist_camera_name
        self.left_camera_name = policy_config.left_camera_name
        self.right_camera_name = policy_config.right_camera_name
        self.api_key = getattr(policy_config, "api_key", None) or os.environ.get(
            "COSMOS3_POLICY_API_KEY"
        )

        width, height = policy_config.image_resolution.lower().split("x")
        self.image_width = int(width)
        self.image_height = int(height)

        self.model = None
        self.actions_buffer: np.ndarray | None = None
        self.current_buffer_index = 0
        self.starting_time: float | None = None
        self._history: collections.deque[dict[str, np.ndarray]] = collections.deque(
            maxlen=self.history_length
        )

    def get_state(self):
        return {
            "actions_buffer": self.actions_buffer,
            "current_buffer_index": self.current_buffer_index,
            "starting_time": self.starting_time,
            "history": list(self._history),
        }

    def set_state(self, state):
        self.actions_buffer = state["actions_buffer"]
        self.current_buffer_index = state["current_buffer_index"]
        self.starting_time = state["starting_time"]
        self._history = collections.deque(state["history"], maxlen=self.history_length)

    def reset(self):
        self.actions_buffer = None
        self.current_buffer_index = 0
        self.starting_time = None
        self._history.clear()

    def _retry(self, attempt_fn, retries, label, on_error=None):
        """Run attempt_fn with exponential backoff, retrying up to `retries` times."""
        last_err: BaseException | None = None
        total_attempts = retries + 1
        for attempt in range(total_attempts):
            try:
                return attempt_fn()
            except Exception as e:  # noqa: BLE001 - endpoint operations may fail in multiple ways
                last_err = e
                if on_error is not None:
                    on_error()
                if attempt < retries:
                    backoff = min(2**attempt, 32)
                    log.warning(
                        "COSMOS3 %s (attempt %d/%d): %s: %s. Retrying in %ss...",
                        label,
                        attempt + 1,
                        total_attempts,
                        type(e).__name__,
                        str(e)[:200],
                        backoff,
                    )
                    time.sleep(backoff)
        raise last_err if last_err else RuntimeError(f"COSMOS3 {label}")

    def prepare_model(self):
        display = f"{self.remote_host}:{self.remote_port}"
        log.info("Connecting to COSMOS3 policy at %s", display)

        def _connect():
            self.model = Cosmos3WebsocketClient(
                self.remote_host,
                self.remote_port,
                api_key=self.api_key,
            )
            log.info("Connected to COSMOS3 policy at %s", display)

        self._retry(_connect, self.connect_retries, "initial connect failed")

    def _infer_with_retry(self, request: dict) -> dict:
        def _on_error():
            self.model = None
            self.actions_buffer = None
            self.current_buffer_index = 0

        def _call():
            if self.model is None:
                self.prepare_model()
            return self.model.infer(request)

        return self._retry(
            _call, self.max_retries, "endpoint call failed", on_error=_on_error
        )

    def _resolve_camera_names(self) -> tuple[str, str, str]:
        wrist_name = self.wrist_camera_name
        left_name = self.left_camera_name
        right_name = self.right_camera_name

        names = list(self.camera_names or [])
        if names:
            wrist_candidates = [name for name in names if "wrist" in name]
            if wrist_candidates:
                wrist_name = wrist_candidates[0]
            exo_candidates = [name for name in names if name != wrist_name]
            if exo_candidates:
                left_name = exo_candidates[0]
                right_name = (
                    exo_candidates[1] if len(exo_candidates) > 1 else exo_candidates[0]
                )

        return wrist_name, left_name, right_name

    @staticmethod
    def _as_obs_dict(observation):
        if isinstance(observation, list):
            if len(observation) > 1:
                log.warning(
                    "COSMOS3 policy received %d observations; using the first one.",
                    len(observation),
                )
            return observation[0]
        return observation

    @staticmethod
    def _downsample_2x(image: np.ndarray) -> np.ndarray:
        half_height = image.shape[0] // 2
        half_width = image.shape[1] // 2
        if image.shape[0] == 2 * half_height and image.shape[1] == 2 * half_width:
            blocks = image.astype(np.float32).reshape(
                half_height,
                2,
                half_width,
                2,
                *image.shape[2:],
            )
            return blocks.mean(axis=(1, 3)).astype(image.dtype)
        return resize_with_pad(image, half_height, half_width)

    def obs_to_model_input(self, obs):
        obs = self._as_obs_dict(obs)
        prompt = self.task.get_task_description()
        wrist_name, left_name, right_name = self._resolve_camera_names()

        missing = [name for name in (wrist_name, left_name) if name not in obs]
        if missing:
            raise KeyError(
                f"COSMOS3 observation is missing camera(s) {missing}. "
                f"Available keys: {sorted(obs.keys())}"
            )

        wrist_image = resize_with_pad(
            obs[wrist_name], self.image_height, self.image_width
        )
        left_full = resize_with_pad(obs[left_name], self.image_height, self.image_width)
        right_source = obs[right_name] if right_name in obs else obs[left_name]
        right_full = resize_with_pad(right_source, self.image_height, self.image_width)
        left_image = self._downsample_2x(left_full)
        right_image = self._downsample_2x(right_full)
        image = np.concatenate(
            [wrist_image, np.concatenate([left_image, right_image], axis=1)]
        )

        qpos = obs["qpos"]
        joint_position = np.asarray(qpos["arm"][:7], dtype=np.float32)
        gripper = np.asarray(qpos["gripper"], dtype=np.float32)
        gripper_position = np.array(
            [np.clip(gripper[0] / self.gripper_closed_position, 0.0, 1.0)],
            dtype=np.float32,
        )
        if gripper_position[0] < 0.1:
            gripper_position[0] = 0.0

        tcp_pose = np.asarray(obs["tcp_pose"], dtype=np.float32)
        eef_pos = tcp_pose[:3]
        # COSMOS3 request uses xyzw, MolmoSpaces sensors use wxyz.
        eef_quat = tcp_pose[3:7][[1, 2, 3, 0]]

        proprio_frame = {
            "joint_position": joint_position,
            "gripper_position": gripper_position,
            "eef_pos": eef_pos,
            "eef_quat": eef_quat,
        }
        if not self._history:
            self._history.extend([proprio_frame] * max(0, self.history_length - 1))
        self._history.append(proprio_frame)
        stacked = {
            k: np.stack([frame[k] for frame in self._history])
            for k in self._HISTORY_KEYS
        }

        return {
            "observation/image": image,
            "observation/joint_position": stacked["joint_position"],
            "observation/gripper_position": stacked["gripper_position"],
            "observation/eef_pos": stacked["eef_pos"],
            "observation/eef_quat": stacked["eef_quat"],
            "prompt": prompt,
        }

    def inference_model(self, model_input):
        if self.starting_time is None:
            self.starting_time = time.time()

        buffer_exhausted = (
            self.actions_buffer is None
            or self.current_buffer_index >= len(self.actions_buffer)
            or self.current_buffer_index >= self.open_loop_horizon
        )
        if buffer_exhausted:
            response = self._infer_with_retry(model_input)
            if "action" in response:
                raw_chunk = response["action"]
            elif "actions" in response:
                raw_chunk = response["actions"]
            else:
                raise KeyError(
                    f"COSMOS3 response missing action key. Available keys: {sorted(response.keys())}"
                )
            chunk = np.asarray(raw_chunk)
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.shape[-1] < 8:
                raise ValueError(
                    f"COSMOS3 action chunk must have at least 8 dims, got {chunk.shape}"
                )
            chunk = chunk.astype(np.float64, copy=True)
            chunk[..., -1] = (chunk[..., -1] > self.grasping_threshold).astype(
                chunk.dtype
            )
            self.actions_buffer = chunk
            self.current_buffer_index = 0

        model_output = self.actions_buffer[self.current_buffer_index]
        self.current_buffer_index += 1
        return model_output

    def model_output_to_action(self, model_output):
        if self.action_space != "jointpos":
            raise NotImplementedError(
                "Cosmos3Policy currently supports only jointpos actions in MolmoSpaces."
            )

        return {
            "arm": np.asarray(model_output[:7], dtype=np.float64).reshape(7),
            "gripper": np.array([float(model_output[7]) * 255.0], dtype=np.float64),
        }

    def close(self):
        if self.model is not None:
            self.model.close()
        self.model = None

    def get_info(self) -> dict:
        info = super().get_info()
        info["policy_name"] = "cosmos3"
        info["policy_endpoint"] = f"{self.remote_host}:{self.remote_port}"
        info["policy_buffer_length"] = self.open_loop_horizon
        info["prompt"] = self.task.get_task_description()
        info["time_spent"] = (
            time.time() - self.starting_time if self.starting_time else None
        )
        return info
