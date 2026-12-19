# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the Sim-Transfer SGLang download cell with offline video responses."""

import json
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

RECIPE = Path(__file__).resolve().parents[2] / "skills/cosmos3-inference-simulation-transfer/references/sglang.md"


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg and FFprobe")
class DownloadTest(unittest.TestCase):
    def test_publish_only_matching_clips(self):
        cells = re.findall(r"^```python\n(.*?)^```", RECIPE.read_text(), re.M | re.S)
        setup = next(cell for cell in cells if "def probe_video(" in cell)
        generate = next(cell for cell in cells if "GENERATION_TIMEOUT =" in cell)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = dict(
                hint="edge", prompt="test", control="edge.mp4", num_frames=3, width=64, height=48, fps=30, seed=1
            )
            requests = Mock()
            requests.post.return_value.json.return_value = {"id": "test", "status": "completed"}
            response = requests.get.return_value
            response.headers = {"content-type": "video/mp4"}
            scope = dict(
                OUTPUT_DIR=root,
                MODEL_ID="test",
                BASE_URL="",
                cases={"edge": case},
                requests=requests,
                subprocess=subprocess,
                Fraction=Fraction,
                time=time,
                json=json,
            )
            exec(setup, scope)

            def clip(frames=3, size="64x48", fps="30"):
                path = root / "response.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=s={size}:r={fps}",
                        "-frames:v",
                        str(frames),
                        "-c:v",
                        "mpeg4",
                        str(path),
                    ],
                    check=True,
                )
                return path.read_bytes()

            target = root / "edge.mp4"
            for fps in ("30", "30000/1001"):
                response.content = clip(fps=fps)
                exec(generate, scope)
                self.assertEqual(scope["outputs"], {"edge": target})
                self.assertEqual(target.read_bytes(), response.content)
            previous = target.read_bytes()
            for label, payload in (
                ("frames", clip(frames=1)),
                ("width", clip(size="32x48")),
                ("height", clip(size="64x32")),
                ("fps", clip(fps="24")),
                ("tolerance", clip(fps="299/10")),
                ("corrupt", b"not a video"),
            ):
                with self.subTest(label=label):
                    response.content = payload
                    with self.assertRaisesRegex(ValueError, "edge") as error:
                        exec(generate, scope)
                    if label != "corrupt":
                        self.assertIn("expected 3 frames, 64x48, 30 FPS", str(error.exception))
                    self.assertEqual(scope["outputs"], {})
                    self.assertEqual(scope["elapsed_seconds"], {})
                    self.assertFalse((root / "edge.mp4.part").exists())
                    self.assertEqual(target.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
