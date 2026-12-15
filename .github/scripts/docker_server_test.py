# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline tests for the shared Docker launcher, with no Docker or GPU dependency."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2] / "skills"
spec = importlib.util.spec_from_file_location(
    "docker_server", ROOT / "cosmos3-inference-generate-media/scripts/docker_server.py"
)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
CID = "a" * 64
ARGS = ["--gpus", "device=0", "--", "image", "serve"]


class TestServer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.present = False
        self.running = True
        self.owner = None
        self.removed = []
        self.launch = None
        mock = patch.object(server, "docker", side_effect=self.fake_docker)
        self.docker = mock.start()
        self.addCleanup(mock.stop)

    def fake_docker(self, action, *args, **kwargs):
        if action == "run":
            self.launch = args
            self.owner = args[args.index("--label") + 1].split("=")[1]
            Path(args[args.index("--cidfile") + 1]).write_text(CID)
            self.present = True
            return CID
        if action == "port":
            self.assertEqual(args, (CID, "8000/tcp"))
            return "127.0.0.1:42819"
        if action == "inspect":
            self.assertEqual(args[-1], CID)
            return self.owner if "cosmos.run" in args[1] else str(self.running).lower()
        if action == "ps":
            self.assertIn("-aq", args)
            self.assertIn("id=" + CID, args)
            return CID if self.present else ""
        if action == "logs":
            return "server log"
        if action == "rm":
            self.assertEqual(args, ("-f", CID))
            self.removed.append(CID)
            self.present = False
            return CID
        self.fail(action)

    @patch.object(server, "ready", return_value=True)
    def test_profiles(self, ready):
        for profile in ("trt-single", "trt", "vllm"):
            directory = self.run_dir / profile
            directory.mkdir()
            server.start(directory, profile, ARGS)
            self.assertEqual(
                self.launch[self.launch.index("-p") + 1], "127.0.0.1::8000"
            )
            self.assertNotIn("--name", self.launch)
            self.assertEqual(server.MPI_CHECK in self.launch, profile == "trt-single")
            ready.assert_called_with("http://127.0.0.1:42819", profile == "vllm")
            self.assertEqual(
                (directory / "url").read_text().strip(), "http://127.0.0.1:42819"
            )
            with self.assertRaises(ValueError):
                server.start(directory, profile, ARGS)
            self.assertTrue(self.present)
            server.stop(directory)
            server.stop(directory)
            self.assertFalse((directory / "url").exists())
        self.assertEqual(self.removed, [CID] * 3)

    def test_multiple_gpus_rejected_for_probe(self):
        with self.assertRaises(ValueError):
            server.start(
                self.run_dir, "trt-single", ["--gpus", "all", "--", "image", "serve"]
            )
        self.docker.assert_not_called()

    def test_early_exit(self):
        self.running = False
        with self.assertRaisesRegex(RuntimeError, "exited"):
            server.start(self.run_dir, "trt", ARGS)
        self.assertEqual(self.removed, [CID])
        self.assertEqual(
            (self.run_dir / "server.log").read_text().strip(), "server log"
        )

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            server.start(self.run_dir, "trt", ARGS, wait=0)
        self.assertEqual(self.removed, [CID])

    @patch.object(server, "ready", return_value=True)
    def test_foreign_label(self, _):
        server.start(self.run_dir, "trt", ARGS)
        self.owner = "someone else"
        with self.assertRaisesRegex(RuntimeError, "another run"):
            server.stop(self.run_dir)
        self.assertEqual(self.removed, [])

    @patch.object(server.time, "sleep")
    @patch.object(server, "ready", return_value=True)
    def test_delayed_removal(self, _, sleep):
        server.start(self.run_dir, "trt", ARGS)
        failure = subprocess.CalledProcessError(1, "docker rm")
        self.docker.side_effect = [CID, self.owner, "logs", failure, CID, CID, ""]
        server.stop(self.run_dir)
        sleep.assert_called_once_with(20)
        self.assertFalse((self.run_dir / "url").exists())

    @patch.object(server.time, "sleep")
    @patch.object(server, "ready", return_value=True)
    def test_removal_errors(self, _, sleep):
        server.start(self.run_dir, "trt", ARGS)
        for result in (subprocess.CalledProcessError(1, "docker rm"), ""):
            self.docker.side_effect = [
                CID,
                self.owner,
                "logs",
                result,
                CID,
                result,
                CID,
            ]
            with self.assertRaises((subprocess.CalledProcessError, RuntimeError)):
                server.stop(self.run_dir)

    @patch.object(subprocess, "run")
    def test_readiness(self, run):
        for reply, vllm, expected in (
            ("\n503", False, False),
            ("\n200", False, True),
            ('{"data":[]}\n200', True, False),
            ('{"data":[{"id":"m"}]}\n200', True, True),
        ):
            run.return_value = subprocess.CompletedProcess([], 0, reply)
            self.assertEqual(server.ready("http://127.0.0.1", vllm), expected)
            self.assertIn("--max-time", run.call_args.args[0])

    def test_probe_fallback(self):
        for probe, result in (
            ("true", "native"),
            ('[[ "$OMPI_MCA_pml" == ob1 ]]', "ob1"),
            ("false", ""),
        ):
            script = (
                "unset OMPI_MCA_pml\ntimeout() { " + probe + "; }\n" + server.MPI_CHECK
            )
            proc = subprocess.run(
                [
                    "bash",
                    "-c",
                    script,
                    "probe",
                    "bash",
                    "-c",
                    'echo "${OMPI_MCA_pml:-native}"',
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            self.assertEqual(proc.stdout.strip(), result)
            self.assertEqual(proc.returncode == 0, bool(result))


if __name__ == "__main__":
    unittest.main()
