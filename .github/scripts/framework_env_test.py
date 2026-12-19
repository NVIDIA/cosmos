# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline setup tests. A Git stub supplies an isolated checkout, without a network or GPU."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import bump_framework_rev

SKILLS = Path(__file__).resolve().parents[2] / "skills"
HELPER = SKILLS / "framework-env.sh"
PIN = bump_framework_rev.DEFAULT.search(HELPER.read_text()).group(1)


class FrameworkEnvironmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.checkout = self.work / "work trees" / "repo"
        self.hub = self.work / "shared" / "hub"
        self.blobs = self.hub / "models--nvidia--Cosmos3-Nano" / "blobs"
        self.blobs.mkdir(parents=True)
        git = self.work / "git"
        git.write_text("""#!/bin/bash
set -eu
if [[ $1 == clone ]]; then
    [[ $2 == --no-checkout && $3 == https://github.com/NVIDIA/cosmos-framework.git ]]
    mkdir -p "$4/.git" "$4/cosmos_framework/scripts" "$4/.venv/bin"
    ln -s "$TEST_PYTHON" "$4/.venv/bin/python"
    echo 'import os, sys
from pathlib import Path
assert Path(sys.executable) == Path.cwd() / ".venv/bin/python"
assert os.environ["COSMOS_TRAINING"] == "0"
main = None' > "$4/cosmos_framework/scripts/inference.py"
elif [[ $1 == -C && $3 == checkout ]]; then
    [[ $4 == --detach && $5 == "$TEST_PIN" ]]
    echo "$5" > "$2/.git/HEAD"
elif [[ $1 == -C && $3 == diff ]]; then
    test ! -e "$2/.git/dirty"
else
    [[ $1 == -C && $3 == rev-parse && $4 == HEAD ]]
    cat "$2/.git/HEAD"
fi
""")
        git.chmod(0o700)

    def run_helper(self, command, **env):
        return subprocess.run(
            ["bash", "-ceu", command], cwd=self.work, capture_output=True, text=True,
            env={
                "PATH": f"{self.work}:{os.environ['PATH']}",
                "HOME": str(self.work),
                "TEST_PIN": PIN,
                "TEST_PYTHON": sys.executable,
                "HELPER": str(HELPER),
                "COSMOS_FRAMEWORK_ROOT": str(self.checkout),
                "HF_HOME": str(self.hub.parent),
                **env,
            },
        )

    def test_private_fallback_for_symlinked_blobs(self):
        target = self.work / "shared" / "weights"
        target.write_text("untouched")
        blob = self.blobs / "model"
        blob.symlink_to(target)
        proc = self.run_helper('''
source "$HELPER" checkout
LD_LIBRARY_PATH= source "$HELPER" preflight Cosmos3-Nano
cache=$HF_HUB_CACHE
source "$HELPER" preflight Cosmos3-Nano
test "$cache" = "$HF_HUB_CACHE"
echo "$HF_HUB_CACHE"
''')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cache = Path(proc.stdout.splitlines()[-1])
        self.assertEqual(cache.parent, self.checkout)
        self.assertEqual(cache.stat().st_mode & 0o777, 0o700)
        self.assertTrue(blob.is_symlink())
        self.assertEqual(blob.read_text(), "untouched")

    def test_snapshot_links_and_other_models_are_safe(self):
        blob = self.blobs / "model"
        blob.touch()
        other = self.hub / "models--nvidia--Cosmos3-Edge" / "blobs"
        other.mkdir(parents=True)
        (other / "missing").symlink_to("missing-file")
        snapshot = self.blobs.parent / "snapshots" / "main"
        snapshot.mkdir(parents=True)
        (snapshot / "weights").symlink_to(blob)
        proc = self.run_helper('''
source "$HELPER" checkout
source "$HELPER" preflight Cosmos3-Nano
test -z "${HF_HUB_CACHE:-}"
''')
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_hub_override_takes_precedence(self):
        (self.blobs / "broken").symlink_to("missing-file")
        override = self.work / "preferred"
        proc = self.run_helper(
            'source "$HELPER" checkout && source "$HELPER" preflight Cosmos3-Nano && echo "$HF_HUB_CACHE"',
            HF_HUB_CACHE=str(override),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[-1], str(override))

    def test_report_failed_import(self):
        proc = self.run_helper(
            'source "$HELPER" checkout && echo "raise ImportError" > cosmos_framework/scripts/inference.py '
            '&& source "$HELPER" preflight'
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ImportError", proc.stderr)

    def test_two_level_checkout_and_preflight(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as root:
            proc = self.run_helper(
                'source "$HELPER" checkout && source "$HELPER" preflight',
                COSMOS_FRAMEWORK_ROOT=root,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_reject_nonempty_non_repository_even_through_symlink(self):
        alias = self.work / "deep" / "alias"
        alias.parent.mkdir()
        target = self.work / "existing files"
        target.mkdir()
        (target / "keep").touch()
        alias.symlink_to(target)
        proc = self.run_helper('source "$HELPER" checkout', COSMOS_FRAMEWORK_ROOT=str(alias))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not a Framework checkout", proc.stderr)

    def test_incomplete_blob_is_preserved(self):
        partial = self.blobs / "weights.incomplete"
        partial.write_text("partial")
        proc = self.run_helper('''
source "$HELPER" checkout
source "$HELPER" preflight Cosmos3-Nano
test -d "$HF_HUB_CACHE"
''')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(partial.read_text(), "partial")

    def test_tracked_changes_are_preserved(self):
        self.assertEqual(self.run_helper('source "$HELPER" checkout').returncode, 0)
        dirty = self.checkout / ".git/dirty"
        dirty.touch()
        self.assertNotEqual(self.run_helper('source "$HELPER" checkout').returncode, 0)
        self.assertTrue(dirty.exists())

    def test_wrong_head_preserved(self):
        self.assertEqual(self.run_helper('source "$HELPER" checkout').returncode, 0)
        head = self.checkout / ".git/HEAD"
        head.write_text("another-commit")
        self.assertNotEqual(self.run_helper('source "$HELPER" checkout').returncode, 0)
        self.assertEqual(head.read_text(), "another-commit")

    def launcher_fixture(self):
        """Reject any unpinned sync and replace the installer with a local fixture."""
        for name, script in {
            "uv": """[[ $1 == --version ]] || exit 93
echo 'uv 0.8.17'""",
            "curl": """[[ $2 == https://astral.sh/uv/0.11.29/install.sh ]] || exit 94
cat <<'INSTALL'
set -eu
echo install >> "$HOME/calls"
mkdir -p "$UV_INSTALL_DIR"
cp "$HOME/pinned-uv" "$UV_INSTALL_DIR/uv"
INSTALL""",
            "pinned-uv": """if [[ $1 == --version ]]; then echo 'uv 0.11.29'; exit 0; fi
[[ $* == "sync --locked --all-extras --group=$COSMOS3_UV_GROUP" ]] || exit 95
[[ $PWD == "$COSMOS_FRAMEWORK_ROOT" ]] || exit 96
echo "$*" >> "$HOME/calls"
exit "${SYNC_EXIT:-0}" """,
        }.items():
            stub = self.work / name
            stub.write_text("#!/bin/bash\nset -eu\n" + script + "\n")
            stub.chmod(0o700)
        return {
            "LAUNCHER": str(SKILLS / "run-framework.sh"),
            "COSMOS3_UV_GROUP": "cu130-train",
            "HF_TOKEN": "test-environment-only",
            "CUDA_VISIBLE_DEVICES": "3",
        }

    def test_shared_cache_and_private_destination_are_separate(self):
        env = self.launcher_fixture()
        (self.blobs / "model").symlink_to("missing")
        self.assertEqual(self.run_helper('source "$HELPER" checkout', **env).returncode, 0)
        private = self.checkout / f".cosmos-framework-hub-{os.geteuid()}"
        private.symlink_to(self.hub)
        proc = self.run_helper('bash "$LAUNCHER" setup "$COSMOS_FRAMEWORK_ROOT"', **env)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("owner-only", proc.stderr)
        self.assertTrue(private.is_symlink())

    def test_av_across_fresh_shells(self):
        env = self.launcher_fixture()
        (self.blobs / "shared-blob").symlink_to("unavailable")
        setup = self.run_helper('bash "$LAUNCHER" setup "$COSMOS_FRAMEWORK_ROOT"', **env)
        self.assertEqual(setup.returncode, 0, setup.stderr)
        cache = self.checkout / f".cosmos-framework-hub-{os.geteuid()}"
        self.assertEqual(cache.stat().st_mode & 0o777, 0o700)
        (cache / "sentinel").touch()
        inference = self.checkout / "cosmos_framework/scripts/inference.py"
        inference.write_text("""import json, os, sys
from pathlib import Path
main = None
assert os.environ["HF_TOKEN"] == "test-environment-only"
assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
assert (Path(os.environ["HF_HUB_CACHE"]) / "sentinel").is_file()
if __name__ == "__main__":
    assert os.environ["WORLD_SIZE"] == "1"
    assert Path(sys.executable) == Path(os.environ["UV_PROJECT_ENVIRONMENT"]) / "bin/python"
    Path("invocation.json").write_text(json.dumps(sys.argv[1:]))
""")
        flags = ["--parallelism-preset=latency", "-i", "custom inputs/scene.jsonl", "-o", "my results",
                 "--checkpoint-path", "Cosmos3-Nano", "--video-save-quality", "8", "--image_size", "480",
                 "--seed", "0", "--benchmark", "--no-guardrails"]
        for args in (flags, ["-i", "other.jsonl", "-o", "inverse", "--checkpoint-path=Cosmos3-Nano", "--resume"]):
            launched = self.run_helper('bash "$LAUNCHER" av "$COSMOS_FRAMEWORK_ROOT" ' + shlex.join(args), **env)
            self.assertEqual(launched.returncode, 0, launched.stderr)
            self.assertNotIn(env["HF_TOKEN"], launched.stdout + launched.stderr)
            self.assertEqual(json.loads((self.work / "invocation.json").read_text()), args)
        self.assertEqual((self.work / "calls").read_text().splitlines(),
                         ["install", "sync --locked --all-extras --group=cu130-train"])

    def test_av_failed_sync_is_never_reused(self):
        env = self.launcher_fixture()
        setup = 'bash "$LAUNCHER" setup "$COSMOS_FRAMEWORK_ROOT"'
        self.assertEqual(self.run_helper(setup, **env, SYNC_EXIT="35").returncode, 35)
        self.assertFalse((self.checkout / ".venv/.cosmos-framework-sync").exists())
        self.assertEqual(self.run_helper(setup, **env).returncode, 0)
        env["COSMOS3_UV_GROUP"] = "cu128-train"
        self.assertEqual(self.run_helper(setup, **env).returncode, 0)
        self.assertEqual((self.work / "calls").read_text().count("sync --locked"), 3)

    def test_image_launch_with_tee_and_external_venv(self):
        env = self.launcher_fixture()
        external = self.work / "separate env"
        env.update(UV_PROJECT_ENVIRONMENT=str(external), LD_LIBRARY_PATH="/usr/local/cuda/compat:/driver/lib64")
        self.assertEqual(self.run_helper('source "$HELPER" checkout', **env).returncode, 0)
        (external / "bin").mkdir(parents=True)
        (external / "bin/python").symlink_to(sys.executable)
        (self.checkout / "cosmos_framework/scripts/inference.py").write_text("""import os, sys
from pathlib import Path
assert Path(sys.executable) == Path(os.environ["UV_PROJECT_ENVIRONMENT"]) / "bin/python"
assert os.environ["LD_LIBRARY_PATH"] == "/usr/local/cuda/compat:/driver/lib64"
main = None
""")
        torchrun = external / "bin/torchrun"
        torchrun.write_text("""#!/bin/bash
set -eu
[[ $LD_LIBRARY_PATH == "/usr/local/cuda/compat:/driver/lib64" && $CUDA_VISIBLE_DEVICES == 3 ]]
[[ $HF_TOKEN == test-environment-only ]]
[[ ${HF_HUB_CACHE:-} == "$EXPECTED_CACHE" ]]
printf '%s\\n' "$@" > invocation.txt
exit "${TORCHRUN_EXIT:-0}"
""")
        torchrun.chmod(0o700)
        (self.blobs / "bad-blob").symlink_to("missing")
        cache = self.checkout / f".cosmos-framework-hub-{os.geteuid()}"
        setup = self.run_helper(
            'bash "$LAUNCHER" setup "$COSMOS_FRAMEWORK_ROOT" Cosmos3-Edge Cosmos3-Nano',
            **env,
        )
        self.assertEqual(setup.returncode, 0, setup.stderr)
        self.assertTrue(cache.is_dir())  # Nano, the second model, needed the private cache.
        edge = self.hub / "models--nvidia--Cosmos3-Edge"
        edge.mkdir()
        (edge / "blobs").symlink_to("missing")
        for checkpoint in ("Cosmos3-Edge", "Cosmos3-Nano", "/custom checkpoint"):
            args = ["--parallelism-preset=throughput", "--no-guardrails", "--checkpoint-path", checkpoint,
                    "--seed=0", "-i", "payload folder/input.json", "-o", "custom outputs"]
            if checkpoint == "/custom checkpoint":
                args.append("--resume")
            cmd = ('set -o pipefail; bash "$LAUNCHER" image "$COSMOS_FRAMEWORK_ROOT" '
                   + shlex.join(args) + ' 2>&1 | tee launch.log')
            env["EXPECTED_CACHE"] = str(cache) if checkpoint.startswith("Cosmos3-") else ""
            launched = self.run_helper(cmd, **env)
            self.assertEqual(launched.returncode, 0, launched.stdout + launched.stderr)
            self.assertNotIn(env["HF_TOKEN"], (self.work / "launch.log").read_text())
            self.assertEqual((self.work / "invocation.txt").read_text().splitlines(),
                             ["--nproc-per-node=1", "-m", "cosmos_framework.scripts.inference", *args])
        self.assertEqual(self.run_helper(cmd, **env, TORCHRUN_EXIT="37").returncode, 37)
        self.assertEqual((self.work / "calls").read_text().splitlines(),
                         ["install", "sync --locked --all-extras --group=cu130-train"])

    def test_all_native_prompts_match_checkout(self):
        prompts = [case["prompt"] for path in SKILLS.glob("*/eval/eval.config")
                   for case in json.loads(path.read_text())["evals"] if case["id"].startswith("framework-")]
        self.assertTrue(prompts)
        for prompt in prompts:
            self.assertIn(f"cosmos-framework.git at revision {PIN}", prompt)
            self.assertIn("/app/worktrees/repo", prompt)
            self.assertIn("framework-env.sh", prompt)


if __name__ == "__main__":
    unittest.main()
