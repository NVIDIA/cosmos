# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline checks for action inputs, AV artifacts, WSM results, and LiDAR outputs."""

import importlib.util
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SKILLS = Path(__file__).resolve().parents[2] / "skills"
AUTO = SKILLS / "cosmos3-inference-simulation-auto"
sys.path.insert(0, str(AUTO / "scripts" / "helpers"))
sys.path.insert(0, str(SKILLS / "cosmos3-inference-action-inverse-dynamics" / "scripts"))
sys.path.insert(0, str(SKILLS / "cosmos3-inference-action-forward-dynamics" / "scripts"))
import auto_helpers  # noqa: E402
import forward_inputs  # noqa: E402
import prepare_bridge  # noqa: E402
import prepare_example  # noqa: E402
import prepare_robot  # noqa: E402
import prepare_umi  # noqa: E402
from verify_av import verify_av  # noqa: E402


class UmiTest(unittest.TestCase):
    root = SKILLS / "cosmos3-inference-action" / "assets" / "umi_lerobot_example"

    def test_camera_and_state_rate(self):
        info = json.loads((self.root / "meta/info.json").read_text())
        self.assertEqual(prepare_umi.recording_rate(info), 60)
        for key, value in (("robot_type", "Bridge"), ("fps", 20)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                prepare_umi.recording_rate({**info, key: value})
        camera = info["features"][prepare_umi.CAMERA]["info"]
        del camera["video.fps"]
        with self.assertRaisesRegex(ValueError, "video.fps"):
            prepare_umi.recording_rate(info)
        for rate in (0, 59.94):
            camera["video.fps"] = rate
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "positive whole-number recording rate"):
                prepare_umi.recording_rate({**info, "fps": rate})

    def test_window(self):
        rows = [{"episode_index": 2, "task_index": 1, "frame_index": i, "timestamp": i / 60} for i in range(40, 57)]
        forward_inputs.check_window(rows, 60)
        with self.assertRaisesRegex(ValueError, "17 observations"):
            forward_inputs.check_window(rows[:-1], 60)
        for key, value in (("episode_index", 3), ("task_index", 0), ("frame_index", 42), ("timestamp", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                forward_inputs.check_window([*rows[:-1], {**rows[-1], key: value}], 60)

    def test_episode_clock(self):
        for start in (0, 61441, 245761):
            rows = [
                {
                    "episode_index": 0,
                    "task_index": 0,
                    "frame_index": i,
                    "timestamp": struct.unpack("f", struct.pack("f", i / 60))[0],
                }
                for i in range(start, start + 17)
            ]
            with self.subTest(start=start):
                forward_inputs.check_window(rows, 60, float32=True)
                for row in rows:
                    row["timestamp"] += 1 / 60
                with self.assertRaisesRegex(ValueError, "offset 0"):
                    forward_inputs.check_window(rows, 60, float32=True)

    def test_nonzero_window_without_framework(self):
        # Exercise both helpers in the dependency-free skills job. Each row has a
        # different RGB pixel and ten distinct action values.
        def sample(start):
            video = MagicMock(shape=(3, 17, 1, 1))
            video[:, 0].permute(1, 2, 0).numpy.return_value = bytes([start % 256, 10, 20])
            action = MagicMock(shape=(16, 10))
            action.tolist.return_value = [[i * 10 + j for j in range(10)] for i in range(start, start + 16)]
            return {"action": action, "video": video, "ai_caption": "move"}

        dataset = MagicMock(action_dim=10, action_names=["gripper"], action_normalization="quantile")
        dataset.__getitem__.side_effect = sample
        dataset._episodes = {0: {}}
        dataset._video_path.return_value = "camera.mp4"
        modules = {
            "cosmos_framework.datasets.generator.action.utils.domain_utils": MagicMock(get_action_dim=lambda _: 10),
            "PIL": MagicMock(),
        }
        modules["PIL"].Image.fromarray.side_effect = lambda pixels: MagicMock(
            save=lambda path: Path(path).write_bytes(pixels)
        )
        for helper, domain, view, fps, first in (
            (prepare_umi, "umi", "wrist_view", 60, 400),
            (prepare_bridge, "bridge_orig_lerobot", "ego_view", 5, 12),
        ):
            dataset.domain_name, dataset.viewpoint = domain, view
            dataset.fps, dataset._info = fps, {}
            dataset._rows = [
                {"episode_index": 0, "task_index": 0, "frame_index": i, "timestamp": i / fps} for i in range(first + 17)
            ]
            root = self.root if helper is prepare_umi else BridgeTest.root
            with (
                self.subTest(domain=domain),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(sys.modules, modules),
                patch.object(helper, "load_dataset", return_value=dataset),
            ):
                out = Path(tmp) / "out"
                helper.prepare(root, out, start=first)
                self.assertEqual((out / "observation.png").read_bytes(), bytes([first % 256, 10, 20]))
                times = json.loads((out / "provenance.json").read_text())["episode_timestamps_s"]
                self.assertEqual(times, [i / fps for i in range(first, first + 17)])
                actions = json.loads((out / "actions.json").read_text())
                self.assertEqual(actions, [list(range(i * 10, i * 10 + 10)) for i in range(first, first + 16)])
                with self.assertRaisesRegex(ValueError, "17 observations"):
                    helper.prepare(root, out / "short", start=first + 1)

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "UMI decoding requires the Framework environment with LeRobot",
    )
    def test_cup_episode(self):
        import av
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
            tail = run / "tail"
            prepare_umi.prepare(self.root, tail, start=400)
            source = json.loads((tail / "provenance.json").read_text())
            self.assertEqual(source["frame_indices"], list(range(400, 417)))
            with av.open(source["video"]) as clip, Image.open(tail / "observation.png") as image:
                frame = next(frame for i, frame in enumerate(clip.decode(video=0)) if i == 400)
                self.assertEqual(image.tobytes(), frame.to_image().tobytes())
            with self.assertRaisesRegex(ValueError, "17 observations"):
                prepare_umi.prepare(self.root, run / "short", start=401)


class PreparedTest(unittest.TestCase):
    assets = SKILLS / "cosmos3-inference-action" / "assets"

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Requires Pillow")
    def test_lighthouse_is_one_camera_request(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            image = self.assets / "images/lighthouse_720.png"
            actions = self.assets / "actions/camera_action.json"
            prepare_example.prepare("camera_pose", image, actions, output, "Approach the lighthouse")
            request = json.loads((output / "request.json").read_text())
            self.assertEqual((request["domain"], request["view"], request["fps"]), ("camera_pose", "ego_view", 30))
            self.assertFalse(request.get("chain"))
            self.assertEqual(json.loads((output / "actions.json").read_text()), json.loads(actions.read_text()))
            with Image.open(output / "observation.png") as frame:
                self.assertEqual(frame.size, (640, 480))
            self.assertEqual(
                json.loads((output / "provenance.json").read_text())["sources"]["image"]["sha256"],
                prepare_robot.digest(image),
            )

    @staticmethod
    def agibot():
        return {
            "domain_name": "agibotworld",
            "view_point": "concat_view",
            "fps": 10,
            "image_size": 480,
            "action_chunk_size": 16,
            "action_shape_per_chunk": [16, 29],
            "num_chunks": 4,
            "action_chunks": [[[i / 10] * 29 for _ in range(16)] for i in range(4)],
            "prompt": "Pick up items",
        }

    def test_agibot_checks_every_chunk_before_flattening(self):
        data = self.agibot()
        for field in ("num_chunks", "domain_name", "view_point", "fps", "prompt", "image_size"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepare_example.agibot_rows({**data, field: None})
        chunks = data["action_chunks"]
        for count in (True, 1.0):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "num_chunks"):
                prepare_example.agibot_rows({**data, "num_chunks": count, "action_chunks": chunks[:1]})
        chunks[1].append(chunks[2].pop())
        with self.assertRaisesRegex(ValueError, "16 actions"):
            prepare_example.agibot_rows(data)
        chunks[2].append(chunks[1].pop())
        chunks[3][-1].pop()
        with self.assertRaisesRegex(ValueError, "29 finite"):
            prepare_example.agibot_rows(data)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Requires Pillow")
    def test_agibot_workflow(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image, actions, output = root / "input.png", root / "fixture.json", root / "out"
            data = self.agibot()
            actions.write_text(json.dumps(data))
            Image.new("RGB", (640, 720)).save(image)
            prepare_example.prepare("agibotworld", image, actions, output)
            request = json.loads((output / "request.json").read_text())
            self.assertEqual(request["prompt"], data["prompt"])
            self.assertEqual((request["domain"], request["view"], request["fps"]), ("agibotworld", "concat_view", 10))
            self.assertTrue(request["chain"] and request["generated_only"])
            rows = json.loads((output / "actions.json").read_text())
            self.assertEqual(rows, [row for chunk in data["action_chunks"] for row in chunk])
            self.assertEqual(json.loads((output / "provenance.json").read_text())["chunk_starts"], [0, 16, 32, 48])

    def test_bad_prepared_rows(self):
        for rows in ([], [[1] * 9] * 59, [[0] * 10] * 60, [[False] * 9] * 60, [[float("nan")] * 9] * 60):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                prepare_example.validate_rows(rows, 60, 9)


class RobotTest(unittest.TestCase):
    assets = SKILLS / "cosmos3-inference-action" / "assets"
    fractal = assets / "fractal_lerobot_example"

    @staticmethod
    def rows(n, fps):
        return [
            {"episode_index": 0, "task_index": 0, "frame_index": i, "timestamp": i / fps, "pose": i**2}
            for i in range(n)
        ]

    def test_hands_use_one_stride_and_the_matched_subtask(self):
        camera = "observation.images.main"
        info = {
            "robot_type": "human_demo",
            "fps": 30,
            "features": {camera: {"dtype": "video", "video_info": {"video.fps": 30}}},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "meta").mkdir()
            (root / "meta/info.json").write_text(json.dumps(info))
            recipe = prepare_robot.RECIPES["hand_pose"]
            rows = self.rows(35, 30)
            for row in rows:
                row.update({field: [0.0] * width for field, width in recipe.fields.items()})
                row["subtask_index"] = 7
            dataset = MagicMock(_rows=rows, _source_stride=2, _valid_starts=[0, 2], _subtasks={7: "Unscrew | Turn"})
            dataset.__getitem__.return_value = {}
            with patch.object(prepare_robot, "load_dataset", return_value=dataset), patch.object(
                forward_inputs, "save_window"
            ) as save:
                prepare_robot.prepare("hand_pose", root, root / "run", start=2)
                dataset.__getitem__.assert_called_once_with(1)
                self.assertEqual(save.call_args.args[1]["ai_caption"], "Unscrew")
                self.assertEqual([r["frame_index"] for r in save.call_args.args[2]], list(range(2, 35, 2)))
                self.assertEqual(len(dataset._rows), 35)
                rows[6]["observation.state.hand_left_cam"].pop()
                with self.assertRaisesRegex(ValueError, "63 finite values"):
                    prepare_robot.prepare("hand_pose", root, root / "bad", start=2)

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "Hand decoding requires the Framework environment with LeRobot",
    )
    def test_hand_recording_and_subtask_boundary(self):
        root = Path(os.environ.get("COSMOS_ROOT", ""))
        hand = root / "cookbooks/cosmos3/generator/action/assets/human_hand_pose_lerobot_example"
        if not hand.is_dir():
            self.skipTest("Set COSMOS_ROOT to the Framework skills directory with the hand example")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hand"
            prepare_robot.prepare("hand_pose", hand, out)
            request = json.loads((out / "request.json").read_text())
            actions = json.loads((out / "actions.json").read_text())
            self.assertEqual(request["prompt"], "unscrew nut with screwdriver")
            self.assertEqual(request["fps"], 15)
            self.assertEqual([len(row) for row in actions], [57] * 16)
            # Camera, right wrist, right fingertips, left wrist and left fingertips.
            for row, col, expected in (
                (0, 0, -0.006826),
                (0, 9, -0.175394),
                (1, 22, 0.813529),
                (7, 33, -0.072652),
                (15, 56, 0.350159),
            ):
                self.assertAlmostEqual(actions[row][col], expected, places=5)
            # In task 0 the subtask changes from unscrewing to putting the tool down at row 287.
            with self.assertRaisesRegex(ValueError, "subtask"):
                prepare_robot.prepare("hand_pose", hand, out / "mixed", start=270)

    def test_ur_resamples_observations_before_pose_deltas(self):
        info = {
            "robot_type": "ur_1rgb",
            "fps": 30,
            "features": {"observation.images.camera_top": {"dtype": "video", "info": {"video.fps": 30}}},
        }
        plan = prepare_robot.alignment_for(self.assets, "robomind-ur", info)
        rows = self.rows(51, 30)
        aligned, timing = prepare_robot.aligned_window(rows, 2, 16, 30, plan)
        indices = list(range(2, 51, 3))
        self.assertEqual(timing["state_frame_indices"], indices)
        self.assertEqual(timing["video_frame_indices"], indices)
        self.assertEqual([r["pose"] for r in aligned], [i**2 for i in indices])
        self.assertEqual([r["timestamp"] for r in aligned], [i / 30 for i in indices])
        # A bad row between two selected samples still makes the interval invalid.
        rows[3]["episode_index"] = 1
        with self.assertRaisesRegex(ValueError, "boundary"):
            prepare_robot.aligned_window(rows, 2, 16, 30, plan)
        info["fps"] = 25
        with self.assertRaisesRegex(ValueError, "rates differ"):
            prepare_robot.alignment_for(self.assets, "robomind-ur", info)
        info["features"]["observation.images.camera_top"]["info"]["video.fps"] = 25
        with self.assertRaisesRegex(ValueError, "interpolation"):
            prepare_robot.alignment_for(self.assets, "robomind-ur", info)

    def test_fractal_rejects_stale_counts_before_loading(self):
        info = json.loads((self.fractal / "meta/info.json").read_text())
        for field, value in (("total_frames", 36), ("total_frames", 38), ("total_episodes", 2)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                prepare_robot.alignment_for(self.fractal, "fractal", {**info, field: value})
        camera = info["features"]["observation.images.image"]["info"]
        camera["video.fps"] = 30
        with self.assertRaisesRegex(ValueError, "video.fps"):
            prepare_robot.alignment_for(self.fractal, "fractal", info)
        camera["video.fps"] = 3
        del info["total_frames"]
        with self.assertRaisesRegex(ValueError, "total_frames"):
            prepare_robot.alignment_for(self.fractal, "fractal", info)

    def test_dual_franka_rejects_stale_frame_count(self):
        domain = "robomind-franka-dual"
        recipe = prepare_robot.RECIPES[domain]
        info = {
            "robot_type": recipe.robot_type,
            "total_episodes": 1,
            "total_frames": 476,
            "fps": 10,
            "features": {cam: {"dtype": "video", "info": {"video.fps": 30}} for cam in recipe.cameras},
        }
        # Stand in for the large Framework recording with a state file and three distinct views.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "data/chunk-000/file-000.parquet"]
            paths.extend(root / "videos" / camera / "chunk-000/file-000.mp4" for camera in recipe.cameras)
            for index, path in enumerate(paths):
                path.parent.mkdir(parents=True)
                path.write_bytes(bytes([index]))
            files = tuple((1, prepare_robot.digest(path)) for path in paths)
            example = prepare_robot.EXAMPLES[domain]._replace(files=files)
            with patch.dict(prepare_robot.EXAMPLES, {domain: example}):
                with self.assertRaisesRegex(ValueError, "total_frames"):
                    prepare_robot.alignment_for(root, domain, info)
                info["total_frames"] = 477
                self.assertEqual(prepare_robot.alignment_for(root, domain, info), prepare_robot.Alignment(3, 1))
                for camera in recipe.cameras:
                    info["features"][camera]["info"]["video.fps"] = 10
                    with self.assertRaisesRegex(ValueError, "video.fps"):
                        prepare_robot.alignment_for(root, domain, info)
                    info["features"][camera]["info"]["video.fps"] = 30
                # Matching sizes alone must not allow an unrelated camera recording.
                paths[-1].write_bytes(b"x")
                with self.assertRaisesRegex(ValueError, "video files"):
                    prepare_robot.alignment_for(root, domain, info)

    def test_fractal_last_aligned_window(self):
        info = json.loads((self.fractal / "meta/info.json").read_text())
        plan = prepare_robot.alignment_for(self.fractal, "fractal", info)
        rows = self.rows(37, 3)
        aligned, timing = prepare_robot.aligned_window(rows, 19, 16, 3, plan)
        self.assertEqual(timing["state_frame_indices"], list(range(20, 37)))
        self.assertEqual(timing["video_frame_indices"], list(range(19, 36)))
        self.assertEqual(aligned[0]["pose"], 20**2)
        self.assertEqual(aligned[0]["timestamp"], 19 / 3)
        self.assertEqual(rows[20]["timestamp"], 20 / 3)
        with self.assertRaisesRegex(ValueError, "observations"):
            prepare_robot.aligned_window(rows, 20, 16, 3, plan)
        # Another recording of the same length has no implied offset.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(prepare_robot.alignment_for(Path(tmp), "fractal", info).state_offset, 0)
        with self.assertRaisesRegex(ValueError, "ur_1rgb"):
            prepare_robot.alignment_for(self.fractal, "robomind-ur", info)

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "Robot decoding requires the Framework environment with LeRobot",
    )
    def test_bundled_fractal(self):
        import av
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fractal"
            prepare_robot.prepare("fractal", self.fractal, out, start=19)
            request = json.loads((out / "request.json").read_text())
            actions = json.loads((out / "actions.json").read_text())
            self.assertEqual((request["domain"], request["view"], request["fps"]), ("fractal", "ego_view", 3))
            self.assertEqual(len(actions), 16)
            self.assertTrue(all(len(row) == 10 for row in actions))
            self.assertAlmostEqual(actions[0][0], -0.14916617, places=5)
            source = self.fractal / "videos/observation.images.image/chunk-000/file-000.mp4"
            with av.open(str(source)) as clip, Image.open(out / "observation.png") as image:
                frame = next(frame for i, frame in enumerate(clip.decode(video=0)) if i == 19)
                self.assertEqual(image.tobytes(), frame.to_image().tobytes())

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "Robot decoding requires the Framework environment with LeRobot",
    )
    def test_fractal_rejects_redirected_episode(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fractal"
            shutil.copytree(self.fractal, root)
            meta = root / "meta/episodes/chunk-000/file-000.parquet"
            episode = pq.read_table(meta)
            camera = "videos/observation.images.image"
            video = root / camera / "chunk-000/file-000.mp4"
            shutil.copyfile(video, video.with_name("file-001.mp4"))
            for key, value in (
                (f"{camera}/file_index", 1),
                (f"{camera}/from_timestamp", 1.0),
                (f"{camera}/to_timestamp", 10.0),
                ("data/file_index", 1),
                ("dataset_from_index", 1),
            ):
                with self.subTest(key=key):
                    field = episode.schema.field(key)
                    edited = episode.set_column(
                        episode.schema.get_field_index(key), field, pa.array([value], type=field.type)
                    )
                    pq.write_table(edited, meta)
                    with self.assertRaisesRegex(ValueError, "episode"):
                        prepare_robot.prepare("fractal", root, root / "out")
            pq.write_table(episode, meta)
            states = root / "data/chunk-000/file-000.parquet"
            shutil.copyfile(states, states.with_name("file-001.parquet"))
            with self.assertRaisesRegex(ValueError, "state"):
                prepare_robot.prepare("fractal", root, root / "out")

    def test_validate_robot_fields_before_slicing(self):
        row = {"frame_index": 12, "observation.states.end_effector": [0.0] * 12, "actions.joint_position": [0.0] * 16}
        dual = prepare_robot.RECIPES["robomind-franka-dual"]
        prepare_robot.check_robot_rows([row], dual)
        with self.assertRaisesRegex(ValueError, "6 finite values"):
            prepare_robot.check_robot_rows([row], prepare_robot.RECIPES["robomind-franka"])
        for value in ([0.0] * 15, [0.0] * 15 + [float("nan")], [0.0] * 15 + [True]):
            row["actions.joint_position"] = value
            with self.assertRaisesRegex(ValueError, "16 finite values.*frame 12"):
                prepare_robot.check_robot_rows([row], dual)

    def test_dual_franka_camera_and_state_clocks(self):
        plan = prepare_robot.EXAMPLES["robomind-franka-dual"].alignment
        rows = self.rows(477, 10)
        aligned, timing = prepare_robot.aligned_window(rows, 142, 16, 10, plan)
        self.assertEqual(timing["video_frame_indices"], list(range(142, 159)))
        self.assertEqual(timing["state_frame_indices"], list(range(426, 475, 3)))
        self.assertEqual(aligned[-1]["pose"], 474**2)
        self.assertEqual(aligned[-1]["timestamp"], 15.8)
        with self.assertRaisesRegex(ValueError, "observations"):
            prepare_robot.aligned_window(rows, 143, 16, 10, plan)

    def test_franka_checks_each_camera(self):
        root = self.assets / "robomind_lerobot_example/franka"
        info = json.loads((root / "meta/info.json").read_text())
        plan = prepare_robot.alignment_for(root, "robomind-franka", info)
        self.assertEqual((plan.video_stride, plan.state_stride), (3, 3))
        info["features"]["observation.images.camera_right"]["info"]["video.fps"] = 10
        with self.assertRaisesRegex(ValueError, "rates differ"):
            prepare_robot.alignment_for(root, "robomind-franka", info)
        with self.assertRaisesRegex(ValueError, "franka_fr3_dual"):
            prepare_robot.alignment_for(root, "robomind-franka-dual", info)

    @unittest.skipUnless(
        importlib.util.find_spec("cosmos_framework") and importlib.util.find_spec("lerobot"),
        "Robot decoding requires the Framework environment with LeRobot",
    )
    def test_bundled_single_franka(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "franka"
            prepare_robot.prepare("robomind-franka", self.assets / "robomind_lerobot_example/franka", out)
            request = json.loads((out / "request.json").read_text())
            actions = json.loads((out / "actions.json").read_text())
            provenance = json.loads((out / "provenance.json").read_text())
            self.assertEqual((request["view"], request["fps"]), ("concat_view", 10))
            self.assertEqual(len(actions), 16)
            self.assertTrue(all(len(row) == 10 for row in actions))
            self.assertAlmostEqual(actions[0][0], -0.02750885, places=5)
            self.assertEqual(provenance["frame_indices"], list(range(0, 49, 3)))
            self.assertEqual(
                [camera["key"] for camera in provenance["alignment"]["cameras"]],
                [f"observation.images.camera_{pos}" for pos in ("top", "left", "right")],
            )
            with Image.open(out / "observation.png") as image:
                self.assertEqual(image.size, (1280, 1072))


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
        for key in ("observation.state", "action"):
            for invalid in (None, [], {"shape": [10]}):
                features = {**info["features"], key: invalid}
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, "seven raw Bridge"):
                    prepare_bridge.recording_rate({**info, "features": features})

    def test_invalid_arguments_before_loading(self):
        for helper in (prepare_bridge, prepare_umi):
            with self.subTest(helper=helper), patch.dict(sys.modules, {"cosmos_framework": None}):
                with self.assertRaisesRegex(ValueError, "positive diffusion step count"):
                    helper.prepare(self.run, self.run, num_inference_steps=0)
                with self.assertRaisesRegex(ValueError, "nonnegative start"):
                    helper.prepare(self.run, self.run, start=-1)
        with self.assertRaisesRegex(ValueError, "positive diffusion step count"):
            prepare_bridge.prepare_pair(self.run, self.path, self.run, "Move", num_inference_steps=0)

    def test_source_errors(self):
        for source, flags, reason in (
            (self.run, [], "not found"),
            (self.root, ["--prompt", "Move"], "recording supplies the task description"),
        ):
            args = ["prepare_bridge.py", str(source), str(self.run), *flags]
            with patch.object(sys, "argv", args), patch("sys.stderr", new_callable=io.StringIO) as stderr:
                with self.assertRaises(SystemExit) as error:
                    prepare_bridge.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn(reason, stderr.getvalue())

    def test_prepared_actions(self):
        actions = [[i + j / 10 for j in range(10)] for i in range(16)]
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

        def encode(count):
            with av.open(str(video), "w") as dest:
                stream = dest.add_stream("mpeg4", rate=5)
                stream.width, stream.height = 32, 32
                for i in range(count):
                    frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (i * 10, 0, 0)))
                    dest.mux(stream.encode(frame))
                dest.mux(stream.encode())

        actions = [[i + j / 10 for j in range(10)] for i in range(16)]
        self.path.write_text(json.dumps(actions))
        encode(18)
        with self.assertRaisesRegex(ValueError, "17 observations"):
            prepare_bridge.prepare_pair(video, self.path, self.run, "Move the pot")
        self.assertFalse(self.run.exists())
        encode(17)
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
        tail = self.run / "tail"
        prepare_bridge.prepare(self.root, tail, start=12)
        source = json.loads((tail / "provenance.json").read_text())
        self.assertEqual(source["frame_indices"], list(range(12, 29)))
        # Row 20 opens the gripper. Bridge uses the current command, not the next.
        actions = json.loads((tail / "actions.json").read_text())
        self.assertEqual([row[-1] for row in actions], [-1.0] * 8 + [1.0] * 8)
        with self.assertRaisesRegex(ValueError, "17 observations"):
            prepare_bridge.prepare(self.root, self.run / "short", start=13)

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
