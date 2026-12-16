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
import prepare_bridge  # noqa: E402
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


class BridgeTest(unittest.TestCase):
    root = SKILLS / "cosmos3-inference-action" / "assets" / "bridge_lerobot_example"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "run"
        self.path = Path(tmp.name) / "actions.json"

    def test_bridge_metadata(self):
        info = json.loads((self.root / "meta/info.json").read_text())
        self.assertEqual(prepare_bridge.recording_rate(info), 5)
        with self.assertRaises(ValueError):
            prepare_bridge.recording_rate({**info, "source_summary": {"dataset_name": "fractal"}})
        info["features"]["action"]["shape"] = [10]
        with self.assertRaises(ValueError):
            prepare_bridge.recording_rate(info)

    def test_prepared_actions(self):
        actions = [[0.1] * 10] * 16
        self.path.write_text(json.dumps(actions))
        self.assertEqual(prepare_bridge.read_actions(self.path), actions)
        for invalid in [actions[:-1], [[0] * 7] * 16, [[True] * 10] * 16, [[float("inf")] * 10] * 16]:
            self.path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                prepare_bridge.read_actions(self.path)

    def test_recording_clock(self):
        times = [2 + i / 5 for i in range(17)]
        forward_inputs.check_timestamps(times, 5)
        for invalid in (times[:-1], [*times, 5.4], [*times[:-1], None], [*times[:-1], 5.5]):
            with self.assertRaises(ValueError):
                forward_inputs.check_timestamps(invalid, 5)

    @unittest.skipUnless(importlib.util.find_spec("av") and importlib.util.find_spec("PIL"), "Requires PyAV and Pillow")
    def test_prepared_pair(self):
        import av
        from PIL import Image

        video = self.run.parent / "clip.mp4"
        with av.open(str(video), "w") as dest:
            stream = dest.add_stream("mpeg4", rate=5)
            stream.width, stream.height = 32, 32
            for i in range(17):
                frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (i * 10, 0, 0)))
                dest.mux(stream.encode(frame))
            dest.mux(stream.encode())
        actions = [[i / 10] * 10 for i in range(16)]
        self.path.write_text(json.dumps(actions))
        prepare_bridge.prepare_pair(video, self.path, self.run, "Move the pot", 4, 20)
        request = json.loads((self.run / "request.json").read_text())
        self.assertEqual((request["domain"], request["view"], request["fps"]), ("bridge_orig_lerobot", "ego_view", 5))
        self.assertEqual((request["prompt"], request["seed"], request["num_inference_steps"]), ("Move the pot", 4, 20))
        self.assertEqual(json.loads(Path(request["actions"]).read_text()), actions)
        with Image.open(request["image"]) as image, av.open(str(video)) as clip:
            self.assertEqual(image.tobytes(), next(clip.decode(video=0)).to_image().tobytes())
        source = json.loads((self.run / "provenance.json").read_text())
        self.assertEqual(source["video_timestamps_s"], [i / 5 for i in range(17)])

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "Bridge decoding requires the Framework environment with LeRobot",
    )
    def test_bridge_episode(self):
        prepare_bridge.prepare(self.root, self.run)
        source = json.loads((self.run / "provenance.json").read_text())
        request = json.loads((self.run / "request.json").read_text())
        self.assertEqual(source["source"]["episode_index"], 46137)
        self.assertEqual(request["prompt"], source["source"]["task"])
        self.assertEqual((request["domain"], request["view"], request["fps"]), ("bridge_orig_lerobot", "ego_view", 5))
        actions = json.loads(Path(request["actions"]).read_text())
        self.assertEqual([len(row) for row in actions], [10] * 16)
        # A second normalization or clipping would change this rotation component.
        self.assertAlmostEqual(actions[11][8], 1.581032, places=4)

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "Long recordings require Framework and LeRobot",
    )
    def test_full_recordings(self):
        for helper, dataset, steps in [(prepare_bridge, self.root, 28), (prepare_umi, UmiTest.root, 416)]:
            out = self.run / str(steps)
            helper.prepare(dataset, out, steps=steps)
            request = json.loads((out / "request.json").read_text())
            self.assertTrue(request["chain"])
            actions = json.loads((out / "actions.json").read_text())
            self.assertEqual(len(actions), steps)
            tail = out / "last"
            helper.prepare(dataset, tail, start=steps - 16)
            self.assertEqual(actions[-16:], json.loads((tail / "actions.json").read_text()))
            with self.assertRaises(ValueError):
                helper.prepare(dataset, out / "too-long", steps=steps + 1)
            with self.assertRaises(ValueError):
                helper.prepare(dataset, out / "short", steps=15)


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
