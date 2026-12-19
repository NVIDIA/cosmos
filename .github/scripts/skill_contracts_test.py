# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the documented skill cells on CPU without downloading models."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bump_framework_rev as pins
from check_framework_skills import check_imports

SKILLS = pins.SKILLS
TRANSFER = SKILLS / "cosmos3-inference-simulation-transfer"
MEDIA = SKILLS / "cosmos3-inference-generate-media"


def blocks(path, language):
    return re.findall(rf"^\x60{{3}}{language}\n(.*?)^\x60{{3}}", path.read_text(), re.S | re.M)


class PinTest(unittest.TestCase):
    def test_moving_links_rejected_even_with_a_valid_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.md"
            with patch.object(pins, "ROOT", Path(tmp)), patch.object(pins, "skill_files", return_value=[path]):
                pin = "f" * 40
                for prefix in (
                    "github.com/NVIDIA/cosmos-framework/blob/",
                    "github.com/NVIDIA/cosmos-framework/tree/",
                    "github.com/nvidia/cosmos-framework/blob/",
                    "media.githubusercontent.com/media/NVIDIA/cosmos-framework/",
                    "raw.githubusercontent.com/NVIDIA/cosmos-framework/",
                ):
                    with self.subTest(prefix=prefix):
                        path.write_text(f"COSMOS_FRAMEWORK_REV={pin}\nhttps://{prefix}main/docs/evaluation.md")
                        with self.assertRaisesRegex(SystemExit, "guide.md:2"):
                            pins.check()

    def test_moving_checkout_default_rejected_even_with_a_pinned_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "framework-env.sh"
            with patch.object(pins, "ROOT", Path(tmp)), patch.object(pins, "skill_files", return_value=[path]):
                for value in ("main", '"${COSMOS_FRAMEWORK_REV:-main}"'):
                    with self.subTest(value=value):
                        path.write_text(f"# https://github.com/NVIDIA/cosmos-framework/tree/{'f' * 40}\n"
                                        f"COSMOS_FRAMEWORK_REV={value}\n")
                        with self.assertRaisesRegex(SystemExit, "framework-env.sh:2"):
                            pins.check()


class ImportTest(unittest.TestCase):
    def test_symbols_and_indented_multiline_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            package = repo / "cosmos_framework"
            package.mkdir()
            guide = repo / "reference.md"
            guide.write_text("    from cosmos_framework.loader import (\n        load as read,\n    )\n")
            with self.assertRaisesRegex(SystemExit, "missing module cosmos_framework.loader"):
                check_imports([guide], repo, False)
            (package / "loader.py").write_text("from .io import load\n")
            self.assertEqual(check_imports([guide], repo, False), 1)
            guide.write_text("from cosmos_framework.loader import dropped\n")
            with self.assertRaisesRegex(SystemExit, "dropped"):
                check_imports([guide], repo, False)


class TransferTest(unittest.TestCase):
    def test_switching_between_release_and_trained_checkpoint(self):
        skill = TRANSFER / "SKILL.md"
        (release,) = [cell for cell in blocks(skill, "bash") if "SIM_TRANSFER_CHECKPOINT_ARGS=(" in cell]
        (trained,) = blocks(TRANSFER / "references/trained-checkpoint.md", "bash")
        calls = [
            cell
            for guide in (skill, TRANSFER / "references/quick-start.md", TRANSFER / "references/transfer-guide.md")
            for cell in blocks(guide, "bash")
            if "-m cosmos_framework.scripts.inference" in cell
        ]
        self.assertEqual(len(calls), 5)
        self.assertTrue(any("/requests/depth.json" in cell for cell in calls))
        with tempfile.TemporaryDirectory(prefix="framework checkout ") as tmp:
            python = Path(tmp) / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text("""#!/bin/bash
if [[ $1 == -m && $2 == cosmos_framework.scripts.inference ]]; then
    printf '%s\\0' "$@" END
elif [[ $1 != */prepare_hf_sample.py ]]; then
    exit 1
fi
""")
            python.chmod(0o700)
            env = dict(
                PATH="/usr/bin:/bin",
                FRAMEWORK_DIR=tmp,
                SIM_TRANSFER_OUTPUT="/depth output",
                SIM_TRANSFER_LONG_OUTPUT="/long output",
                SIM_TRANSFER_SKILL=str(TRANSFER),
                SIM_TRANSFER_DCP_ROOT="/checkpoint 12",
                STAGE0_CKPT_ROOT="/stage 0",
                STAGE2_CKPT_ROOT="/stage 2",
                NANO_HF_DIR="/nano",
                SIM_TRANSFER_TRAINING_BUNDLE="/bundle",
                VIDEO_VAE_PATH="/vae path",
            )
            prelude = 'set -eu\nhf() { echo "/hf release"; }\npython() { "$FRAMEWORK_DIR/.venv/bin/python" "$@"; }\n'
            for use_dcp, setup in [
                (False, release),
                (True, trained),
                (True, release + trained),
                (False, trained + release),
            ]:
                for cell in calls:
                    with self.subTest(use_dcp=use_dcp, cell=cell[:50]):
                        result = subprocess.run(
                            ["bash", "-c", prelude + setup + cell],
                            text=True,
                            env=env,
                            cwd=tmp,
                            check=True,
                            capture_output=True,
                        )
                        self.assertTrue(result.stdout.endswith("END\0"))
                        for call in result.stdout.split("END\0")[:-1]:
                            args = call.split("\0")

                            def value(option):
                                self.assertEqual(args.count(option), 1)
                                return args[args.index(option) + 1]

                            self.assertEqual(value("--checkpoint-path"), "/checkpoint 12" if use_dcp else "/hf release")
                            self.assertEqual(
                                value("--config-file"),
                                "cosmos_framework/configs/simulation/local.py"
                                if use_dcp
                                else "/hf release/config.json",
                            )
                            self.assertEqual(args.count("--experiment-overrides"), int(use_dcp))
                            self.assertEqual(args.count("--use-ema-weights"), int(use_dcp))
                            if use_dcp:
                                self.assertEqual(value("--experiment"), "sim_local_transfer")
                                self.assertIn("model.config.tokenizer.vae_path=/vae path", args)
                                self.assertIn("++model.config._auto_camera_fps=null", args)
                            else:
                                self.assertFalse(any("model.config." in word for word in args))


class WalkthroughTest(unittest.TestCase):
    def test_bash_cells_parse_and_docker_keeps_tokens_out_of_argv(self):
        for guide in [*SKILLS.glob("*/SKILL.md"), *SKILLS.glob("*/references/*.md")]:
            for index, cell in enumerate(blocks(guide, "bash")):
                with self.subTest(guide=guide.name, skill=guide.parent, cell=index):
                    result = subprocess.run(["bash", "-n"], input=cell, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotRegex(cell, r"(?:-e|--env)\s+HF_TOKEN=.*\$")

    def test_reasoner_quickstart_finds_bundled_image_in_a_separate_checkout(self):
        skill = SKILLS / "cosmos3-inference-reasoning"
        cells = blocks(skill / "references/reasoner-readme.md", "bash")
        (prepare,) = [cell for cell in cells if "robot_image.json" in cell and "robot_153.jpg" in cell]
        with tempfile.TemporaryDirectory(prefix="Framework checkout ") as tmp:
            python = Path(tmp) / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            env = dict(os.environ, SKILL_DIR=str(skill), COSMOS3_REPO=tmp)
            subprocess.run(["bash", "-ec", prepare], env=env, cwd=skill, check=True)
            request = json.loads((Path(tmp) / "outputs/cookbooks/cosmos3/reasoner/inputs/robot_image.json").read_text())
            self.assertEqual(Path(request["vision_path"]), skill / "assets/robot_153.jpg")
            self.assertEqual(request["model_mode"], "reasoner")
            self.assertIs(request["enable_sound"], False)


class PayloadTest(unittest.TestCase):
    def test_diffusers_payloads_on_cpu(self):
        plan = json.loads((MEDIA / "eval/eval.config").read_text())
        (case,) = [x for x in plan["evals"] if x["id"] == "diffusers-distilled-payload-cpu"]
        self.assertIs(type(case.get("gpus")), int)
        self.assertEqual(case["gpus"], 0)
        cells = blocks(MEDIA / "references/payloads.md", "python")
        markers = [
            ("COSMOS3_AUDIOVISUAL_ROOT = Path",),
            ("FIXED_SAMPLING =", '"seed": 1234'),
            ("run_with_diffusers.ipynb", "ASSET_SETS ="),
            ("def asset_path(", "def compact_json_file("),
            ("run_with_diffusers.ipynb", "def create_payload("),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OUT=tmp):
            self.addCleanup(os.chdir, Path.cwd())
            os.chdir(MEDIA)
            scope = {}
            for required in markers:
                (cell,) = [code for code in cells if all(item in code for item in required)]
                exec(cell, scope)
            for name in ("t2i", "t2i_distilled", "i2v_distilled"):
                with self.subTest(name=name):
                    path, _, _ = scope["create_payload"](name, backend="diffusers")
                    data = json.loads(path.read_text())
                    for key in ("num_steps", "guidance", "shift"):
                        self.assertEqual(key in data, name == "t2i")


class BimanualTest(unittest.TestCase):
    def test_mixed_action_runs_follow_every_row(self):
        guide = SKILLS / "cosmos3-inference-simulation-bimanual/SKILL.md"
        (inspect,) = [cell for cell in blocks(guide, "bash") if 'python - "$ACTION_PATH"' in cell]
        # The published mixed examples include camera lead-ins and extra switches after row 600.
        camera, robot = "camera_pose", "agibotworld"
        runs = [(camera, 52), (robot, 248), (camera, 300), (robot, 91), (camera, 33), (robot, 176)]
        names = [domain for domain, count in runs for _ in range(count)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed actions.json"
            env = dict(os.environ, ACTION_PATH=str(path))
            data = {"domain_names": names, "action": [[0] * 59] * len(names)}
            path.write_text(json.dumps(data))
            result = subprocess.run(["bash", "-ec", inspect], env=env, check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout.splitlines(), [f"{domain} {count}" for domain, count in runs])

            names.pop()
            path.write_text(json.dumps(data))
            result = subprocess.run(["bash", "-ec", inspect], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("one domain name per action row", result.stderr)
