# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline checks for action inputs, AV artifacts, WSM results, and LiDAR outputs."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SKILLS = Path(__file__).resolve().parents[2] / "skills"
AUTO = SKILLS / "cosmos3-inference-simulation-auto"
sys.path.insert(0, str(AUTO / "scripts" / "helpers"))
sys.path.insert(0, str(SKILLS / "cosmos3-inference-action-inverse-dynamics" / "scripts"))
sys.path.insert(0, str(SKILLS / "cosmos3-inference-action-forward-dynamics" / "scripts"))
import auto_helpers  # noqa: E402
import forward_inputs  # noqa: E402
import prepare_umi  # noqa: E402
from verify_av import verify_av  # noqa: E402


class UmiTest(unittest.TestCase):
    root = SKILLS / "cosmos3-inference-action" / "assets" / "umi_lerobot_example"

    def test_camera_and_state_rate(self):
        info = json.loads((self.root / "meta/info.json").read_text())
        self.assertEqual(prepare_umi.recording_rate(info), 60)
        for key, value in (("robot_type", "Bridge"), ("fps", 20), ("fps", 0), ("fps", 59.94)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                prepare_umi.recording_rate({**info, key: value})

    def test_window(self):
        rows = [{"episode_index": 2, "task_index": 1, "frame_index": i, "timestamp": i / 60} for i in range(40, 57)]
        forward_inputs.check_window(rows, 60)
        with self.assertRaisesRegex(ValueError, "17 observations"):
            forward_inputs.check_window(rows[:-1], 60)
        for key, value in (("episode_index", 3), ("task_index", 0), ("frame_index", 42), ("timestamp", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                forward_inputs.check_window([*rows[:-1], {**rows[-1], key: value}], 60)

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "UMI decoding requires the Framework environment with LeRobot",
    )
    def test_cup_episode(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "cup"
            prepare_umi.prepare(self.root, run)
            request = json.loads((run / "request.json").read_text())
            source = json.loads((run / "provenance.json").read_text())
            self.assertEqual(request["prompt"], "cup arrangement")
            self.assertEqual((request["domain"], request["view"], request["fps"]), ("umi", "wrist_view", 60))
            self.assertEqual(source["frame_indices"], list(range(17)))
            self.assertEqual(source["action_names"][-1], "gripper")
            with Image.open(request["image"]) as image:
                self.assertEqual(image.size, (224, 224))
            actions = json.loads(Path(request["actions"]).read_text())
            self.assertEqual([len(row) for row in actions], [10] * 16)
            # The first gripper width after one pass through the UMI quantile transform.
            self.assertAlmostEqual(actions[0][-1], 0.690917, places=5)


class OutputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "action_inverse_dynamics_av_custom" / "av_inverse_0"
        self.run.mkdir(parents=True)
        self.action = [[0.1] * 9 for _ in range(60)]

    def write_action(self, action):
        data = {"status": "success", "outputs": [{"content": {"action": action}}]}
        (self.run / "sample_outputs.json").write_text(json.dumps(data))

    def test_framework(self):
        self.write_action(self.action)
        verify_av(self.root, "framework")
        with self.assertRaises(FileNotFoundError):
            verify_av(self.run, "framework")
        for bad in ([], self.action[:-1], [[0] * 8] * 60, [[float("nan")] * 9] * 60, [[True] * 9] * 60):
            self.write_action(bad)
            with self.assertRaises(ValueError):
                verify_av(self.root, "framework")

    def test_vllm(self):
        self.write_action(self.action)
        action = {"data": self.action}
        final = {"id": "one", "status": "completed", "action": action}
        for name, value in (("final", final), ("response", {"id": "one"}), ("action", action)):
            (self.run / (name + ".json")).write_text(json.dumps(value))
        verify_av(self.root, "vllm")
        (self.run / "response.json").write_text('{"id":"different"}')
        with self.assertRaises(ValueError):
            verify_av(self.root, "vllm")

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") and importlib.util.find_spec("safetensors"),
        "LiDAR validation requires numpy and safetensors",
    )
    def test_sglang_lidar_ranges(self):
        import numpy as np
        from safetensors.numpy import save_file

        path = self.root / "lidar.safetensors"
        shape = (2, 128, 1800)
        tensors = {
            "range_m": np.zeros(shape, dtype=np.float32),
            "intensity": np.zeros(shape, dtype=np.float16),
            "validity": np.zeros(shape, dtype=np.uint8),
        }
        metadata = {
            "layout": "[sweeps, beams, azimuth]",
            "fps": "10",
            "min_range_m": "5",
            "max_range_m": "100",
            "invalid_range_m": "0",
        }

        def validate(distance, intensity=0.5, valid=1):
            tensors["range_m"][1, 0, 0] = distance
            tensors["intensity"][1, 0, 0] = intensity
            tensors["validity"][1, 0, 0] = valid
            save_file(tensors, path, metadata=metadata)
            auto_helpers.validate_sglang_lidar(path, sweeps=2)

        validate(5)
        validate(100)
        validate(0, intensity=0, valid=0)
        for distance, intensity in ((5, 0), (0, 0.5)):
            with self.subTest(masked=(distance, intensity)), self.assertRaisesRegex(ValueError, "masked"):
                validate(distance, intensity, valid=0)

        # Keep an in-range return in the same sweep as each outlier.
        tensors["range_m"][1, 0, 1] = 50
        tensors["validity"][1, 0, 1] = 1
        for low, high, distance in (
            ("5", "100", 0.1),
            ("5", "100", 1000),
            ("5.0000001", "100", 5),
            ("5", "99.999999", 100),
        ):
            metadata.update(min_range_m=low, max_range_m=high)
            with self.subTest(low=low, high=high, distance=distance), self.assertRaisesRegex(ValueError, "sweep 1"):
                validate(distance)

        metadata.update(min_range_m="2", max_range_m="150")
        validate(2)
        validate(150)

    def test_wsm(self):
        manifest = json.loads((AUTO / "assets/daytime_scene/transfer_auto_wsm.json").read_text())
        video = self.root / "multiview_camera_major.mp4"
        cameras = {v["camera_key"]: self.root / (v["camera_key"] + ".mp4") for v in manifest["multiview"]["views"]}
        for path in [video, *cameras.values()]:
            path.write_bytes(b"probe fixture")
        record = self.root / "sample_outputs.json"
        meta = {"width": 832, "height": 480, "fps": 30}
        args = self.root, video, cameras, manifest
        with patch.object(auto_helpers, "probe_video", return_value=dict(meta, frames=1407)):
            with self.assertRaises(ValueError):
                auto_helpers.save_outputs(*args)
            self.assertFalse(record.exists())
        with patch.object(auto_helpers, "probe_video", side_effect=lambda p: dict(meta, frames=1407 if p == video else 201)):
            with self.assertRaises(ValueError):
                auto_helpers.save_outputs(self.root, video, dict(reversed(cameras.items())), manifest)
            auto_helpers.save_outputs(*args)
            saved = json.loads(record.read_text())
            self.assertEqual(saved["status"], "success")
            self.assertEqual(saved["camera_order"], list(cameras))
            record.unlink()
            next(iter(cameras.values())).unlink()
            with self.assertRaises(FileNotFoundError):
                auto_helpers.save_outputs(*args)
            self.assertFalse(record.exists())


if __name__ == "__main__":
    unittest.main()
