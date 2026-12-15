# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline checks for AV artifact layout and WSM result validation."""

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
import auto_helpers  # noqa: E402
from verify_av import verify_av  # noqa: E402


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
