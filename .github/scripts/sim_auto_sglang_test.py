# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline input provenance checks for the Sim-Auto SGLang recipe."""

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

AUTO = Path(__file__).resolve().parents[2] / "skills/cosmos3-inference-simulation-auto"
CELLS = re.findall(r"^```python\n(.*?)^```", (AUTO / "references/sim-auto-sglang.md").read_text(), re.M | re.S)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Auto sample helpers require NumPy")
class SampleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.output = root / "outputs"
        self.snapshot = root / "snapshots" / ("a" * 40)
        self.root = self.snapshot / "assets/sample_data"
        with patch.object(sys, "path", [str(AUTO / "scripts"), *sys.path]):
            from helpers import daytime_sample
        self.sample = daytime_sample
        self.camera = self.sample.SAMPLE_CAMERAS[0]

    def make_sample(self, content):
        lines = []
        for relative in self.sample.sample_files():
            path = self.root / relative
            path.parent.mkdir(exist_ok=True, parents=True)
            if relative.endswith(".json"):
                chunk = dict(start_frame=0, end_frame=300, caption="daytime")
                path.write_text(json.dumps({"caption_structured": {"0": chunk}}))
            else:
                path.write_bytes(content)
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}")
        (self.root / "SHA256SUMS").write_text("\n".join(lines))

    def test_hub_tag_and_path_compatibility(self):
        self.make_sample(b"video")
        hub = MagicMock()
        hub.snapshot_download.return_value = str(self.snapshot)
        with patch.dict(sys.modules, huggingface_hub=hub):
            root, source = self.sample.fetch_sample_with_source(revision="v1")
            self.assertEqual(root, self.root)
            self.assertEqual(source["sample_revision"], "v1")
            self.assertEqual(source["sample_commit"], self.snapshot.name)
            self.assertEqual(hub.snapshot_download.call_args.kwargs["revision"], "v1")
            self.assertEqual(self.sample.fetch_sample(), self.root)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("httpx", "matplotlib", "IPython", "PIL")),
        "requires the Sim-Auto notebook client dependencies",
    )
    def test_summary_records_source_and_submitted_files(self):
        # A local copy can itself be a Hub cache directory. Its origin is still local.
        def run(content):
            self.make_sample(content)
            scope = {}

            def cell(marker):
                exec(next(code for code in CELLS if marker in code), scope)

            cell("def find_auto_root(")
            with patch("shutil.which", return_value="unused"):
                cell("def write_sample_outputs(")
            cell(" = fetch_sample_with_source(")
            scope["validate_rgb_conditions"] = MagicMock()
            scope["prepare_controls"] = lambda views, base, dest, *a, **kw: scope["stage_conditions"](
                views, dest, field="control_path"
            )
            cell("REQUEST_PATH =")
            scope["httpx"] = MagicMock()
            scope["submit_video_job"] = MagicMock(return_value={"id": "test"})
            scope["download_video"] = MagicMock(return_value="video.mp4")
            cell("video = None")
            scope["validate_video"] = MagicMock(return_value=dict(width=832, height=480, fps=30, frames=2079))
            scope["split_cameras"] = MagicMock(return_value={})
            Path(scope["inputs"][0]).write_bytes(b"changed after submission")
            cell("if video is None:")
            return json.loads((self.output / "rgb/sample_outputs.json").read_text())[0]

        with (
            patch.dict(
                os.environ, SKILL_DIR=str(AUTO), COSMOS3_OUTPUT_DIR=str(self.output), AUTO_SAMPLE_ROOT=str(self.root)
            ),
            patch.object(sys, "path", sys.path.copy()),
            patch("builtins.print"),
        ):
            first = run(b"first")
            second = run(b"other")
            del os.environ["AUTO_SAMPLE_ROOT"]
            hub = MagicMock()
            hub.snapshot_download.return_value = str(self.snapshot)
            with patch.dict(sys.modules, huggingface_hub=hub):
                downloaded = run(b"other")

        self.assertEqual(downloaded["sample_source"], "huggingface")
        self.assertEqual(downloaded["sample_repo"], self.sample.SAMPLE_REPO)
        self.assertEqual(downloaded["sample_revision"], "main")
        self.assertEqual(downloaded["sample_commit"], self.snapshot.name)
        self.assertNotIn("sample_root", downloaded)
        self.assertEqual(first["sample_source"], "local")
        self.assertEqual(first["sample_root"], str(self.root))
        self.assertNotIn("sample_revision", first)
        self.assertEqual(len(first["inputs"]), 14)
        self.assertEqual(
            first["input_sha256"], {name: hashlib.sha256(b"first").hexdigest() for name in first["inputs"]}
        )
        self.assertNotEqual(first["input_sha256"], second["input_sha256"])
        self.assertNotEqual(first["source_sha256"], second["source_sha256"])
        self.assertIn(
            str(self.root / "daytime_scene/captions_with_timestamp" / f"{self.camera}.json"), first["source_sha256"]
        )
        self.assertNotIn(str(self.root / "daytime_scene/captions" / f"{self.camera}.json"), first["source_sha256"])


if __name__ == "__main__":
    unittest.main()
