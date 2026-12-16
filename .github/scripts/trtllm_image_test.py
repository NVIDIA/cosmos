# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline tests of the TensorRT-LLM image request and response files."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


MEDIA = Path(__file__).resolve().parents[2] / "skills/cosmos3-inference-generate-media"
HELPER = MEDIA / "scripts/trtllm_image.py"


class ImageRequestTest(unittest.TestCase):
    def invoke(self, *args, check=True):
        return subprocess.run([sys.executable, HELPER, *args], check=check, capture_output=True)

    def test_smoke_body(self):
        asset = json.loads((MEDIA / "assets/prompts/text2image/robot_draping.json").read_text())
        for model, size, steps, guidance in (
            ("edge", "640x640", 50, 4.0),
            ("edge-fp8", "640x640", 50, 4.0),
            ("nano", "1280x720", 35, 6.0),
        ):
            with self.subTest(model=model):
                body = json.loads(self.invoke("request", model, "--no-guardrails").stdout)
                self.assertIsInstance(body["prompt"], str)
                self.assertEqual(json.loads(body["prompt"]), asset)
                self.assertEqual(
                    body,
                    {
                        "prompt": json.dumps(asset, ensure_ascii=True, separators=(",", ":")),
                        "size": size,
                        "format": "png",
                        "response_format": "b64_json",
                        "max_sequence_length": 4096,
                        "seed": 0,
                        "num_inference_steps": steps,
                        "guidance_scale": guidance,
                        "extra_params": {
                            "use_resolution_template": False,
                            "use_duration_template": False,
                            "use_system_prompt": False,
                            "use_guardrails": False,
                            "enable_audio": False,
                            "output_type": "image",
                        },
                    },
                )

    def test_nested_json_and_invalid_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "my prompt.json"
            asset = {"caption": 'A "quoted" $VAR\nline\\two 雪', "items": [1, {"x": True}]}
            path.write_text(json.dumps(asset))
            body = json.loads(self.invoke("request", "nano", "--prompt", path).stdout)
            self.assertTrue(body["extra_params"]["use_guardrails"])
            self.assertEqual(json.loads(body["prompt"]), asset)
            for invalid in ("{", "[]", json.dumps(json.dumps(asset))):
                path.write_text(invalid)
                result = self.invoke("request", "nano", "--prompt", path, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")

    def test_saved_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "response.json", Path(tmp) / "image.png"
            for invalid in ({}, {"data": [{"b64_json": "??"}]}, {"data": [{"b64_json": "YWJj"}]}):
                source.write_text(json.dumps(invalid))
                self.assertNotEqual(self.invoke("decode", source, output, check=False).returncode, 0)
                self.assertFalse(output.exists())
            source.write_text('{"data":[{"b64_json":"iVBORw0KGgo="}]}')
            self.invoke("decode", source, output)
            self.assertEqual(output.read_bytes(), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
