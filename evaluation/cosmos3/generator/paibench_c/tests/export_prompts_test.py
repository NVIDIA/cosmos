# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The public per-clip files must preserve the launcher's structured prompts."""

import json
import subprocess
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parents[1]


def test_export_prompts_matches_every_task_and_never_overwrites(tmp_path: Path) -> None:
    destination = tmp_path / "prompts"
    command = [
        sys.executable,
        str(RECIPE / "paibench_c_helpers.py"),
        "export-prompts",
        str(destination),
    ]
    subprocess.run(command, cwd=tmp_path, check=True)
    tasks = json.loads((RECIPE / "assets/tasks.json").read_text(encoding="utf-8"))
    assert len(tasks) == len(list(destination.glob("*/prompt.json"))) == 600
    for task in tasks:
        path = destination / task["task_id"] / "prompt.json"
        text = path.read_text(encoding="utf-8")
        assert text == task["prompt"]
        assert isinstance(json.loads(text), dict)

    first = destination / tasks[0]["task_id"] / "prompt.json"
    first.write_text("keep", encoding="utf-8")
    repeated = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert repeated.returncode != 0 and "already exists" in repeated.stderr
    assert first.read_text(encoding="utf-8") == "keep"
