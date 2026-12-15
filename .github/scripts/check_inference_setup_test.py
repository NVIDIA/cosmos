# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline checks of the executable setup blocks. No GPU, network, or system package installs."""

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / "skills"
MEDIA = SKILLS / "cosmos3-inference-generate-media"
AUTO = SKILLS / "cosmos3-inference-simulation-auto"
INSTALL = MEDIA / "scripts/install-standalone.sh"


def bash_cell(path, marker):
    blocks = re.findall(r"^```bash\n(.*?)^```", path.read_text(), re.S | re.M)
    return next(block for block in blocks if marker in block)


class SetupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="cosmos setup ")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self.log = self.work / "commands"
        # Restrict PATH so a typo cannot accidentally call a real package manager.
        for name in ("awk", "bash", "grep", "mkdir"):
            (self.bin / name).symlink_to(shutil.which(name))
        self.command(
            "uv",
            r"""
            echo "$UV_HTTP_TIMEOUT $*" >> "$LOG"
            case "$*" in
              "--no-config --version") echo "uv 0.8.17"; exit ;;
              "--no-config tool run --from uv==0.13.15 uv --no-config "*) shift 7 ;;
              *) exit 30 ;;
            esac
            case "$1 $2" in
              "--version ") echo "uv 0.13.15" ;;
              "pip install")
                if [[ $3 == --help ]]; then echo 'cu130, cu128, xpu'; exit; fi
                exit "${PIP_STATUS:-0}" ;;
              "pip uninstall") exit 0 ;;
              "venv "*)
                mkdir -p "$2/bin"
                : > "$2/bin/activate"
                /bin/ln -s "$PATH/python" "$2/bin/python"
                /bin/ln -s "$PATH/trtllm-serve" "$2/bin/trtllm-serve" ;;
              *) exit 31 ;;
            esac
        """,
        )
        self.command(
            "python",
            r"""
            echo "python $*" >> "$LOG"
            if [[ $* == *"import nvidia"* ]]; then echo "$PWD"; fi
        """,
        )
        self.command("trtllm-serve", "echo --visual_gen_args")

    def command(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -e\n" + body + "\n")
        path.chmod(0o700)

    def run_setup(self, *args, **env):
        return subprocess.run(
            ["bash", *args],
            cwd=self.work,
            env={"PATH": str(self.bin), "LOG": str(self.log), **env},
            capture_output=True,
            text=True,
        )

    def test_diffusers_both_recipes_use_selected_environment(self):
        for recipe in (MEDIA / "SKILL.md", MEDIA / "references/diffusers.md"):
            with self.subTest(recipe=recipe):
                target = self.work / recipe.stem
                block = bash_cell(recipe, "install-standalone.sh")
                result = self.run_setup("-c", block, SKILL_DIR=MEDIA, COSMOS3_DIFFUSERS_VENV=target)
                self.assertEqual(result.returncode, 0, result.stderr)
                log = self.log.read_text()
                self.assertIn(f"--python {target}/bin/python --torch-backend=cu130", log)
                self.assertIn("opencv-python-headless", log)
                self.assertIn("python -I -c import cv2", log)
                self.assertNotIn("--prerelease", log)

    def test_fail_before_venv_for_bad_backend(self):
        result = self.run_setup(INSTALL, "diffusers", COSMOS3_TORCH_BACKEND="unsupported")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(" venv ", self.log.read_text())

    def test_unsatisfied_install_stops_before_import(self):
        for target in ("diffusers", "trtllm"):
            with self.subTest(target=target):
                result = self.run_setup(INSTALL, target, PIP_STATUS="17")
                self.assertEqual(result.returncode, 17)
                self.assertNotIn("python -I", self.log.read_text())

    def test_route_a_from_sibling_skill(self):
        for name in ("ffmpeg", "ffprobe", "mpicc", "mpirun"):
            self.command(name, "exit 0")
        self.command("git", "echo bca6761ab84fbcd58fc7f914eade7de48b32e35e")
        (self.work / "TensorRT-LLM/examples/visual_gen/configs").mkdir(parents=True)
        block = bash_cell(MEDIA / "references/trt-llm.md", "install-standalone.sh")
        result = self.run_setup("-c", block, SKILL_DIR=SKILLS / "cosmos3-inference-transfer")
        self.assertEqual(result.returncode, 0, result.stderr)
        log = self.log.read_text()
        self.assertIn("600 --no-config tool run --from uv==0.13.15", log)
        self.assertIn("tensorrt_llm==1.3.0rc27", log)
        self.assertIn("--prerelease-package nvidia-cutlass-dsl=allow", log)
        self.assertIn("--prerelease-package flash-attn-4=allow", log)
        self.assertNotIn("--prerelease=allow", log)
        self.assertIn("python -I -c import tensorrt_llm", log)

    def test_transfer_checks_server_encoder_before_launch(self):
        transfer = SKILLS / "cosmos3-inference-transfer"
        self.command("ffmpeg", 'if [[ $1 != -version ]]; then echo "$*" >> "$LOG"; exit 23; fi')
        self.command("ffprobe", "exit 0")
        self.command("trtllm-serve", 'echo launched >> "$LOG"')
        for doc in ("SKILL.md", "references/trt-llm.md"):
            block = bash_cell(transfer / doc, "--check-h264")
            result = self.run_setup("-c", block, SKILL_DIR=str(transfer))
            self.assertEqual(result.returncode, 23, result.stderr)
            calls = self.log.read_text()
            self.assertIn("-c:v libx264", calls)
            self.assertIn("-f mp4", calls)
            self.assertNotIn("launched", calls)

    def test_wsm_checks_both_tools_without_sudo_as_root(self):
        self.command("apt-get", 'echo "$*" >> "$LOG"')
        self.command("ffmpeg", "echo libx264")
        self.command("ffprobe", "exit 42")
        block = bash_cell(AUTO / "scripts/wsm/README.md", "libegl-dev")
        result = self.run_setup("-c", block.replace("EUID", "0"))
        self.assertEqual(result.returncode, 42)
        self.assertIn("install -y ffmpeg", self.log.read_text())

    def test_old_policy_builder_fails_before_download(self):
        recipe = SKILLS / "cosmos3-inference-action-policy/references/trt-edge-llm.md"
        block = bash_cell(recipe, "trt.INetworkDefinition")
        (self.work / "tensorrt.py").write_text("__version__='10.13.3.9'\nclass INetworkDefinition: pass\n")
        (self.bin / "python3").symlink_to(sys.executable)
        self.command("tensorrt-edgellm-build", 'echo builder >> "$LOG"')
        result = self.run_setup("-c", block, EDGELLM_ROOT=".", POLICY_ENGINE_DIR=".", POLICY_CHECKPOINT=".")
        self.assertIn("lacks INetworkDefinition.add_rotary_embedding", result.stderr)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
