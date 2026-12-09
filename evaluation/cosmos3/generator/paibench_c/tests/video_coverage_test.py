# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the launcher's evaluation stage with a stub scorer."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "run_paibench_c.sh"


class VideoCoverageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.output = root / "outputs" / "Cosmos3-Nano" / "edge"
        self.videos = self.output / "videos"
        self.videos.mkdir(parents=True)
        self.eval_args = root / "eval-args"
        scorer = root / "bin" / "torchrun"
        scorer.parent.mkdir()
        scorer.write_text(
            "#!/bin/bash\n"
            'printf "%s\\n" "$@" > "$EVAL_ARGS"\n'
            'while [[ "$1" != --output_path ]]; do shift; done\n'
            'printf \'{"global": {}}\\n\' > "$2"\n'
        )
        scorer.chmod(0o755)
        scorer.with_name("python").symlink_to(sys.executable)
        assets = root / "assets"
        assets.mkdir()
        (assets / "tasks.json").write_text(json.dumps([{"task_id": f"task_{i:04}"} for i in [2, 0, 1]]))
        self.dataset = root / "data"
        for folder, extension in (("videos", "mp4"), ("captions", "json")):
            target = self.dataset / folder
            target.mkdir(parents=True)
            for i in range(3):
                (target / f"task_{i:04}.{extension}").touch()
        self.env = {
            **os.environ,
            "COSMOS3_UV_ENV": str(root),
            "PAIBENCH_UV_ENV": str(root),
            "COSMOS3_NUM_GPUS": "4",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "PAIBENCH_EVAL_ROOT": str(root),
            "PAIBENCH_C_ROOT": str(root),
            "PAIBENCH_C_DATASET_ROOT": str(self.dataset),
            "PAIBENCH_C_OUTPUT_ROOT": str(root / "outputs"),
            "PAIBENCH_C_NUM_SAMPLES": "2",
            "PAIBENCH_C_CHECKPOINT": "Cosmos3-Nano",
            "PAIBENCH_C_MODALITIES": "edge",
            "SKIP_EVAL": "0",
            "EVAL_ARGS": str(self.eval_args),
        }

    def write_videos(self, **sizes):
        for task_id, size in sizes.items():
            with (self.videos / f"{task_id}.mp4").open("wb") as video:
                video.truncate(size)

    def run_evaluation(self):
        source = LAUNCHER.read_text()
        helpers = source[source.index("log()") : source.index("# -- locate")]
        min_size = next(line for line in source.splitlines() if line.startswith("_min_valid_bytes="))
        stage = source[source.index('if [[ "$SKIP_EVAL" == "1" ]]') :]
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f"{helpers}\n{min_size}\n{stage}"],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )

    def test_same_count_with_wrong_id_is_rejected(self):
        self.write_videos(task_0000=50000, task_0002=50000)
        run = self.run_evaluation()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Missing (1): task_0001", run.stderr)
        self.assertIn("Unexpected (1): task_0002", run.stderr)
        self.assertFalse(self.eval_args.exists())

    def test_missing_or_undersized_video_never_reaches_scorer(self):
        self.write_videos(task_0000=49999)
        run = self.run_evaluation()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Missing (1): task_0001", run.stderr)
        self.assertIn("Invalid or undersized (1): task_0000", run.stderr)
        self.assertFalse(self.eval_args.exists())

    def test_two_videos_for_one_task_are_rejected(self):
        self.write_videos(task_0000=50000, task_0000__1=50000, task_0001=50000)
        run = self.run_evaluation()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Duplicate (1): task_0000", run.stderr)
        self.assertFalse(self.eval_args.exists())

    def test_missing_reference_never_reaches_scorer(self):
        self.write_videos(task_0000=50000, task_0001=50000)
        (self.dataset / "captions" / "task_0001.json").unlink()
        run = self.run_evaluation()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Missing reference video or caption (1): task_0001", run.stderr)
        self.assertFalse(self.eval_args.exists())

    def test_manifest_controls_coverage_and_rank_count(self):
        # Legacy JSONL files lack a final newline.
        (self.output / "input.jsonl").write_text('{"name":"task_0002"}')
        self.write_videos(task_0002__1=50000)
        run = self.run_evaluation()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("--nproc_per_node\n1\n", self.eval_args.read_text())

    def test_evaluation_only_without_manifest_uses_sorted_task_ids(self):
        self.write_videos(task_0000=50000, task_0001=50000)
        run = self.run_evaluation()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("--nproc_per_node\n2\n", self.eval_args.read_text())


if __name__ == "__main__":
    unittest.main()
