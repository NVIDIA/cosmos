# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline setup tests. A Git stub supplies an isolated checkout, without a network or GPU."""

import json
import os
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

    def test_reject_shallow_target_even_through_symlink(self):
        alias = self.work / "deep" / "alias"
        alias.parent.mkdir()
        alias.symlink_to("/tmp")
        proc = self.run_helper('source "$HELPER" checkout', COSMOS_FRAMEWORK_ROOT=str(alias))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("three directories deep", proc.stderr)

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
