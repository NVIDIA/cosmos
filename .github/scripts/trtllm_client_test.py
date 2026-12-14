# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the Action client launcher offline with stub uv and Python."""

import subprocess
import tempfile
import unittest
from pathlib import Path

ACTION = Path(__file__).resolve().parents[2] / "skills/cosmos3-inference-action"
LAUNCH = ACTION / "scripts/trtllm-client.sh"


class ActionClientTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "client work"
        self.client = self.work / "client.py"
        self.artifacts = self.root / "artifacts"
        self.python = self.work / ".venv-client/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.write_text(
            "#!/bin/bash\nset -eu\n[[ $1 == -I && ! -v LD_LIBRARY_PATH && ! -v PYTHONPATH ]]\n"
            'if [[ $2 == - ]]; then cat; exit "${PROBE_EXIT:-0}"; fi\n'
            'printf "%s\\n" "$2" "$COSMOS_ACTION_SKILL" "$COSMOS_ROOT" "$COSMOS3_TRTLLM_ACTION_OUTPUT_ROOT"\n'
        )
        self.python.chmod(0o755)
        uv = self.root / "uv"
        uv.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        uv.chmod(0o755)

    def launch(self, *args, **extra):
        env = dict(PATH=f"{self.root}:/bin", HOME=str(self.root), PYTHONPATH="server", LD_LIBRARY_PATH="server")
        return subprocess.run(
            ["bash", LAUNCH, self.work, self.artifacts, *args],
            cwd=self.root,
            env={**env, **extra},
            capture_output=True,
            text=True,
        )

    def test_setup_and_fresh_shell(self):
        setup = self.launch()
        self.assertEqual(setup.returncode, 0, setup.stderr)
        self.assertIn(f"--python\n{self.python}\n", setup.stdout)
        self.assertIn("imageio\nimageio-ffmpeg\n", setup.stdout)
        run = self.launch(self.client)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("imageio.v3", run.stdout)
        self.assertEqual(
            run.stdout.splitlines()[-4:],
            [
                str(self.client),
                str(ACTION),
                str(self.root / "worktrees/cosmos-framework/.agents/skills"),
                str(self.artifacts / "outputs"),
            ],
        )

    def test_bad_path_or_failed_import_stops_before_request(self):
        self.assertEqual(self.launch("client.py").returncode, 2)
        run = self.launch(self.client, PROBE_EXIT="17")
        self.assertEqual(run.returncode, 17)
        self.assertNotIn(str(self.client), run.stdout)


if __name__ == "__main__":
    unittest.main()
