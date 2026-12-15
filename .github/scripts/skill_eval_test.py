# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check the shared-input rules against the shipped cases, without fetching a driver or running evaluations."""

import fnmatch
import unittest
from pathlib import Path

import skill_eval as adapter

SKILLS = Path(__file__).resolve().parents[2] / "skills"


class SharedInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {
            path.parents[1].name: {entry["id"] for entry in adapter.execution_cases(path)}
            for path in SKILLS.glob("*/eval/eval.config")
        }

    def test_real_paths_and_case_patterns(self):
        for path, consumers in adapter.SHARED_INPUTS.items():
            with self.subTest(path=path):
                self.assertTrue((SKILLS / path).exists())
                for name, patterns in consumers.items():
                    for pattern in patterns:
                        self.assertTrue(fnmatch.filter(self.cases[name], pattern), (name, pattern))

    def test_framework_helpers_follow_documented_consumers(self):
        for helper in ("framework-env.sh", "run-framework.sh"):
            documented = {
                name for name in self.cases if helper in (SKILLS / name / "eval/eval.config").read_text()
            }
            self.assertEqual(adapter.SHARED_INPUTS[helper], {name: ("framework-*",) for name in documented})

    def test_parent_skills_and_shared_server_paths(self):
        rules = adapter.SHARED_INPUTS
        self.assertEqual(set(rules[f"{adapter.ACTION}/SKILL.md"]), {*adapter.DYNAMICS, adapter.POLICY})
        self.assertEqual(set(rules[adapter.SIMULATION]), set(adapter.SIMULATORS))
        installer = rules[f"{adapter.MEDIA}/scripts/install-standalone.sh"]
        self.assertEqual(set(installer), {adapter.MEDIA, adapter.TRANSFER, *adapter.DYNAMICS})
        for name in (*adapter.DYNAMICS, adapter.TRANSFER):
            self.assertEqual(installer[name], ("trtllm-nano-*",))
        for pattern in installer[adapter.MEDIA]:
            self.assertFalse(fnmatch.filter(["trtllm-edge-fp8-t2i", "diffusers-distilled-payload-cpu"], pattern))
        docker = rules[f"{adapter.MEDIA}/scripts/docker_server.py"]
        self.assertEqual(docker[adapter.POLICY], ("vllm-*",))
        self.assertEqual(docker[adapter.REASONING], ("tensorrt-llm-*",))
        self.assertEqual(rules[f"{adapter.AUTO}/scripts/install-ffmpeg.sh"][adapter.TRANSFER], ("trtllm-*",))


if __name__ == "__main__":
    unittest.main()
