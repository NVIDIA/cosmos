# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU regression tests for PAIBench-G sharded motion-smoothness scoring."""

from __future__ import annotations

import compileall
import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "run_motion_smoothness_sharded.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("paibench_g_motion_runner", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _strict_parse_json(path: Path) -> object:
    def reject_const(token: str) -> None:
        raise ValueError(f"unexpected non-standard JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_const)


class _IsolatedSuiteMixin:
    """Fixture builders executed inside a startup-isolated (-s / PYTHONNOUSERSITE=1) interpreter."""

    runner = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if sys.flags.no_user_site:
            cls.runner = _load_runner_module()

    def setUp(self) -> None:
        super().setUp()
        if not sys.flags.no_user_site:
            self.skipTest("executed via SubprocessDelegatedSuiteTest when outer runner lacks -s")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.repo_root = self.root / "scorer_repo"
        self.eval_root = self.repo_root / "generation"
        self.pbench_dir = self.eval_root / "pbench"
        self.pbench_dir.mkdir(parents=True)
        (self.pbench_dir / "__init__.py").write_text("", encoding="utf-8")
        (self.eval_root / "pyproject.toml").write_text(
            '[project]\nname = "pbench"\nversion = "0.1.0"\n', encoding="utf-8"
        )
        (self.eval_root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        (self.eval_root / "scorer_environment.freeze.txt").write_text("numpy==1.26.4\n", encoding="utf-8")

        self.patches_dir = self.root / "patches"
        self.patches_dir.mkdir()
        (self.patches_dir / "compat.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")

        self.config = self.eval_root / "pbench" / "AMT-S.yaml"
        self.config.write_text("model: AMT-S\n", encoding="utf-8")

        # Default checkpoint lives outside evaluator_root (.vbench_cache/amt_model/amt-s.pth),
        # matching run_with_cosmos_framework.ipynb.
        self.checkpoint = self.repo_root / ".vbench_cache" / "amt_model" / "amt-s.pth"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"AMT-WEIGHTS-V1")

        self.videos_dir = self.root / "videos"
        self.videos_dir.mkdir()
        self.video_a = self.videos_dir / "0000.mp4"
        self.video_b = self.videos_dir / "0001.mp4"
        self.video_a.write_bytes(b"fake-mp4-a")
        self.video_b.write_bytes(b"fake-mp4-b")

        self.output_dir = self.root / "shards"
        self.result_file = self.root / "motion_smoothness_sharded_eval_results.json"
        self._write_scorer({"0000.mp4": "0.25", "0001.mp4": "0.75"}, default_expr="0.50")

    def _write_scorer(self, mapping: dict[str, str], *, default_expr: str = "1.0") -> Path:
        scorer_file = self.pbench_dir / "motion_smoothness.py"
        branches = "\n".join(
            f"        if name == {name!r}:\n            return {expr}" for name, expr in sorted(mapping.items())
        )
        code = (
            "from pathlib import Path\n\n"
            "class MotionSmoothness:\n"
            "    def __init__(self, config, ckpt, device='cuda'):\n"
            "        self.config = config\n"
            "        self.ckpt = ckpt\n"
            "        self.device = device\n\n"
            "    def motion_score(self, video_path):\n"
            "        name = Path(video_path).name\n"
            f"{branches}\n"
            f"        return {default_expr}\n"
        )
        scorer_file.write_text(code, encoding="utf-8")
        return scorer_file

    def _make_spec(
        self,
        *,
        eval_root: Path | None = None,
        videos_dir: Path | None = None,
        output_dir: Path | None = None,
        result_file: Path | None = None,
        patches_dir: Path | None = None,
    ):
        return self.runner.ScoringIdentitySpec.from_paths(
            evaluator_root=eval_root or self.eval_root,
            config=self.config,
            checkpoint=self.checkpoint,
            videos_dir=videos_dir or self.videos_dir,
            output_dir=output_dir or self.output_dir,
            result_file=result_file or self.result_file,
            patches_dir=patches_dir,
        )

    @contextlib.contextmanager
    def _as_cli_sys_path(self):
        """Match the sys.path seen when SCRIPT_PATH is launched directly via CLI."""
        skip = {"", str(Path.cwd().resolve()), str(Path(__file__).resolve().parent)}
        cli_sys_path = [
            str(SCRIPT_PATH.resolve().parent),
            *(p for p in sys.path if p and str(Path(p).resolve()) not in skip),
        ]
        with mock.patch.object(sys, "path", cli_sys_path):
            yield

    def _run_cli(
        self,
        *extra_args: str,
        videos_dir: Path | None = None,
        output_dir: Path | None = None,
        result_file: Path | None = None,
        expected_count: int = 2,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            "-s",
            str(SCRIPT_PATH),
            "--evaluator-root",
            str(self.eval_root),
            "--videos-dir",
            str(videos_dir or self.videos_dir),
            "--config",
            str(self.config),
            "--checkpoint",
            str(self.checkpoint),
            "--output-dir",
            str(output_dir or self.output_dir),
            "--result-file",
            str(result_file or self.result_file),
            "--task",
            "t2v",
            "--model-name",
            "Cosmos3-Nano",
            "--expected-count",
            str(expected_count),
            "--gpus",
            "0",
            *extra_args,
        ]
        env = {**os.environ, "PYTHONNOUSERSITE": "1", **(extra_env or {})}
        return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=30)


class MotionSmoothnessIntegrityTest(_IsolatedSuiteMixin, unittest.TestCase):
    def test_spawn_end_to_end_and_resume_finite_controls(self) -> None:
        # Score first video via --limit 1, then expand expected_count? No: manifest tracks target videos.
        # Simulate an interrupted 2-video run where worker_00.json completed video_a, then resume finishes video_b.
        spec = self._make_spec()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        videos = self.runner.discover_videos(self.videos_dir)
        with self._as_cli_sys_path():
            manifest = self.runner.build_manifest(
                task="t2v",
                model_name="Cosmos3-Nano",
                videos=videos,
                identity_spec=spec,
            )
        self.runner.prepare_manifest(self.output_dir, self.result_file, manifest)
        digest = manifest["scoring_identity"]["digest"]
        self.runner.write_json_atomic(
            self.output_dir / "worker_00.json",
            [{"video_path": str(self.video_a), "video_results": 0.25, "evaluator_digest": digest}],
        )

        proc = self._run_cli()
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("saved=1 pending=1", proc.stdout)

        merged = _strict_parse_json(self.result_file)
        assert isinstance(merged, dict)
        mean_score, ordered = merged["motion_smoothness"]
        self.assertAlmostEqual(mean_score, 0.5, places=9)
        self.assertEqual(
            ordered,
            [
                {"video_path": str(self.video_a), "video_results": 0.25},
                {"video_path": str(self.video_b), "video_results": 0.75},
            ],
        )

    def test_nonfinite_and_boolean_worker_scores_fail_without_checkpointing(self) -> None:
        bad_cases = [
            ("nan", "float('nan')"),
            ("pos_inf", "float('inf')"),
            ("neg_inf", "float('-inf')"),
            ("bool_true", "True"),
            ("bool_false", "False"),
        ]
        for label, bad_expr in bad_cases:
            with self.subTest(case=label):
                out_dir = self.root / f"shards_{label}"
                res_file = self.root / f"result_{label}.json"
                self._write_scorer({"0000.mp4": "0.40", "0001.mp4": bad_expr})
                proc = self._run_cli(output_dir=out_dir, result_file=res_file)
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(res_file.exists())

                shard_records = _strict_parse_json(out_dir / "worker_00.json")
                assert isinstance(shard_records, list)
                self.assertEqual(len(shard_records), 1)
                self.assertEqual(shard_records[0]["video_path"], str(self.video_a))
                self.assertAlmostEqual(shard_records[0]["video_results"], 0.40)

        # Fixing the transient NaN for the same scorer version? Wait: editing scorer changes identity (#361)!
        # Verify transient runtime NaN recovery WITHOUT changing scorer source (via env-driven fault injection).
        out_retry = self.root / "shards_transient"
        res_retry = self.root / "result_transient.json"
        (self.pbench_dir / "motion_smoothness.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "class MotionSmoothness:\n"
            "    def __init__(self, c, k, d='cuda'): pass\n"
            "    def motion_score(self, vp):\n"
            "        if Path(vp).name == '0001.mp4' and os.environ.get('INJECT_NAN') == '1':\n"
            "            return float('nan')\n"
            "        return 0.4 if Path(vp).name == '0000.mp4' else 0.8\n",
            encoding="utf-8",
        )
        env_fail = {**os.environ, "PYTHONNOUSERSITE": "1", "INJECT_NAN": "1"}
        cmd = [
            sys.executable,
            "-s",
            str(SCRIPT_PATH),
            "--evaluator-root",
            str(self.eval_root),
            "--videos-dir",
            str(self.videos_dir),
            "--config",
            str(self.config),
            "--checkpoint",
            str(self.checkpoint),
            "--output-dir",
            str(out_retry),
            "--result-file",
            str(res_retry),
            "--task",
            "t2v",
            "--model-name",
            "Cosmos3-Nano",
            "--expected-count",
            "2",
            "--gpus",
            "0",
        ]
        first = subprocess.run(cmd, env=env_fail, capture_output=True, text=True, check=False, timeout=30)
        self.assertNotEqual(first.returncode, 0)
        self.assertFalse(res_retry.exists())

        env_ok = {**os.environ, "PYTHONNOUSERSITE": "1", "INJECT_NAN": "0"}
        resumed = subprocess.run(cmd, env=env_ok, capture_output=True, text=True, check=False, timeout=30)
        self.assertEqual(resumed.returncode, 0, resumed.stderr + resumed.stdout)
        merged = _strict_parse_json(res_retry)
        assert isinstance(merged, dict)
        self.assertAlmostEqual(merged["motion_smoothness"][0], 0.6, places=9)

    def test_strict_json_and_poisoned_checkpoint_rejected_on_resume_and_merge(self) -> None:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            target = self.root / "bad_atomic.json"
            with self.assertRaises(ValueError):
                self.runner.write_json_atomic(target, {"score": bad_val})
            self.assertFalse(target.exists())
            self.assertEqual(list(self.root.glob(".*bad_atomic.json*.tmp")), [])

        spec = self._make_spec()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        videos = self.runner.discover_videos(self.videos_dir)
        manifest = self.runner.build_manifest(task="t2v", model_name="Cosmos3-Nano", videos=videos, identity_spec=spec)
        self.runner.prepare_manifest(self.output_dir, self.result_file, manifest)
        digest = manifest["scoring_identity"]["digest"]

        for raw_token, exc_type in (
            ("NaN", ValueError),
            ("Infinity", ValueError),
            ("-Infinity", ValueError),
            ("true", TypeError),
            ("false", TypeError),
        ):
            with self.subTest(token=raw_token):
                shard = self.output_dir / "worker_00.json"
                shard.write_text(
                    f'[{{"video_path": "{self.video_a}", "video_results": {raw_token}, "evaluator_digest": "{digest}"}}]\n',
                    encoding="utf-8",
                )
                with self.assertRaises(exc_type):
                    self.runner.read_records(shard, expected_digest=digest, require_digest=True)
                with self.assertRaises(exc_type):
                    self.runner.collect_saved_records(self.output_dir, expected_digest=digest)
                with self.assertRaises(exc_type):
                    self.runner.write_merged_result(
                        output_dir=self.output_dir,
                        result_file=self.result_file,
                        videos=[str(v) for v in videos],
                        identity_spec=spec,
                    )

    def test_inplace_evaluator_change_same_size_and_mtime_rejected_everywhere(self) -> None:
        # Exact witness from NVIDIA/cosmos#361: 1.0 -> 2.0 at same path, same byte length, restored mtime.
        scorer_file = self._write_scorer({}, default_expr="1.0")
        orig_stat = scorer_file.stat()

        spec = self._make_spec()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        videos = self.runner.discover_videos(self.videos_dir)
        manifest_a = self.runner.build_manifest(
            task="t2v", model_name="Cosmos3-Nano", videos=videos, identity_spec=spec
        )
        self.runner.prepare_manifest(self.output_dir, self.result_file, manifest_a)
        digest_a = manifest_a["scoring_identity"]["digest"]

        # Checkpoint video_a with score 1.0 under evaluator A.
        self.runner.write_json_atomic(
            self.output_dir / "worker_00.json",
            [{"video_path": str(self.video_a), "video_results": 1.0, "evaluator_digest": digest_a}],
        )

        # Mutate evaluator in place to return 2.0 with identical byte size and restored mtime_ns.
        updated_text = scorer_file.read_text(encoding="utf-8").replace("return 1.0", "return 2.0")
        self.assertEqual(len(updated_text.encode("utf-8")), orig_stat.st_size)
        scorer_file.write_text(updated_text, encoding="utf-8")
        os.utime(scorer_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

        manifest_b = self.runner.build_manifest(
            task="t2v", model_name="Cosmos3-Nano", videos=videos, identity_spec=spec
        )
        self.assertNotEqual(manifest_a["scoring_identity"]["digest"], manifest_b["scoring_identity"]["digest"])
        with self.assertRaisesRegex(RuntimeError, "manifest mismatch"):
            self.runner.prepare_manifest(self.output_dir, self.result_file, manifest_b)

        # CLI resume also rejects instead of combining 1.0 and 2.0 into 1.5.
        resumed = self._run_cli()
        self.assertNotEqual(resumed.returncode, 0)
        self.assertFalse(self.result_file.exists())

        # Even if ALL shards were completed under evaluator A before the in-place scorer edit,
        # calling write_merged_result directly rejects live finalization!
        self.runner.write_json_atomic(
            self.output_dir / "worker_00.json",
            [
                {"video_path": str(self.video_a), "video_results": 1.0, "evaluator_digest": digest_a},
                {"video_path": str(self.video_b), "video_results": 1.0, "evaluator_digest": digest_a},
            ],
        )
        with self.assertRaisesRegex(RuntimeError, "live evaluator/checkpoint identity"):
            self.runner.write_merged_result(
                output_dir=self.output_dir,
                result_file=self.result_file,
                videos=[str(v) for v in videos],
            )

        # Explicit archived mode (verify_live=False) still verifies shard stamps match saved manifest.
        archived_mean = self.runner.write_merged_result(
            output_dir=self.output_dir,
            result_file=self.result_file,
            videos=[str(v) for v in videos],
            verify_live=False,
        )
        self.assertAlmostEqual(archived_mean, 1.0, places=9)

    def test_external_checkpoint_config_patch_lock_and_symlink_mutations_detected(self) -> None:
        # Symlink helper module inside evaluator_root pointing to external file.
        ext_helper = self.root / "external_helper.py"
        ext_helper.write_text("SCALE = 1.0\n", encoding="utf-8")
        (self.pbench_dir / "linked_helper.py").symlink_to(ext_helper)

        proc = self._run_cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        videos = [str(v) for v in self.runner.discover_videos(self.videos_dir)]

        def assert_live_merge_rejects_mutation(mutate_fn, restore_fn) -> None:
            mutate_fn()
            try:
                with self._as_cli_sys_path(), self.assertRaises(RuntimeError):
                    self.runner.write_merged_result(
                        output_dir=self.output_dir,
                        result_file=self.result_file,
                        videos=videos,
                    )
            finally:
                restore_fn()
            with self._as_cli_sys_path():
                mean_ok = self.runner.write_merged_result(
                    output_dir=self.output_dir,
                    result_file=self.result_file,
                    videos=videos,
                )
            self.assertAlmostEqual(mean_ok, 0.5, places=9)

        # 1. External checkpoint outside evaluator_root mutated with identical byte length & restored mtime.
        ckpt_orig = self.checkpoint.read_bytes()
        ckpt_stat = self.checkpoint.stat()

        def mutate_ckpt() -> None:
            self.checkpoint.write_bytes(b"AMT-WEIGHTS-V2")
            os.utime(self.checkpoint, ns=(ckpt_stat.st_atime_ns, ckpt_stat.st_mtime_ns))

        def restore_ckpt() -> None:
            self.checkpoint.write_bytes(ckpt_orig)
            os.utime(self.checkpoint, ns=(ckpt_stat.st_atime_ns, ckpt_stat.st_mtime_ns))

        assert_live_merge_rejects_mutation(mutate_ckpt, restore_ckpt)

        # 2. Symlink target outside evaluator_root mutated with identical byte length & restored mtime.
        helper_orig = ext_helper.read_bytes()
        helper_stat = ext_helper.stat()

        def mutate_symlink_target() -> None:
            ext_helper.write_text("SCALE = 2.0\n", encoding="utf-8")
            os.utime(ext_helper, ns=(helper_stat.st_atime_ns, helper_stat.st_mtime_ns))

        def restore_symlink_target() -> None:
            ext_helper.write_bytes(helper_orig)
            os.utime(ext_helper, ns=(helper_stat.st_atime_ns, helper_stat.st_mtime_ns))

        assert_live_merge_rejects_mutation(mutate_symlink_target, restore_symlink_target)

        # 3. Config file (AMT-S.yaml) mutation with identical byte length & restored mtime.
        cfg_orig = self.config.read_bytes()
        cfg_stat = self.config.stat()

        def mutate_cfg() -> None:
            self.config.write_text("model: AMT-L\n", encoding="utf-8")
            os.utime(self.config, ns=(cfg_stat.st_atime_ns, cfg_stat.st_mtime_ns))

        def restore_cfg() -> None:
            self.config.write_bytes(cfg_orig)
            os.utime(self.config, ns=(cfg_stat.st_atime_ns, cfg_stat.st_mtime_ns))

        assert_live_merge_rejects_mutation(mutate_cfg, restore_cfg)

        # 4. Bundled patches_dir file mutation via ScoringIdentitySpec.
        spec_with_patches = self._make_spec(patches_dir=self.patches_dir)
        d1 = self.runner.build_scoring_identity(spec_with_patches)["digest"]
        (self.patches_dir / "compat.patch").write_text("--- a/x\n+++ b/y\n", encoding="utf-8")
        d2 = self.runner.build_scoring_identity(spec_with_patches)["digest"]
        self.assertNotEqual(d1, d2)

        # 5. Freeze/lock file mutation.
        freeze_file = self.eval_root / "scorer_environment.freeze.txt"
        freeze_orig = freeze_file.read_text(encoding="utf-8")
        assert_live_merge_rejects_mutation(
            lambda: freeze_file.write_text("numpy==1.26.3\n", encoding="utf-8"),
            lambda: freeze_file.write_text(freeze_orig, encoding="utf-8"),
        )

        # 4. Patch file via PAIBENCH_COMPAT_PATCH mutation.
        custom_patch = self.root / "extra.patch"
        custom_patch.write_text("patch-v1\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"PAIBENCH_COMPAT_PATCH": str(custom_patch)}):
            with self.assertRaises(RuntimeError):
                self.runner.write_merged_result(
                    output_dir=self.output_dir,
                    result_file=self.result_file,
                    videos=videos,
                )

        # 5. Broken symlink inside evaluator_root raises ValueError.
        broken = self.pbench_dir / "broken_link.py"
        broken.symlink_to(self.root / "does_not_exist.py")
        try:
            with self.assertRaises(ValueError):
                self.runner.build_scoring_identity(self._make_spec())
        finally:
            broken.unlink()

    def test_nested_output_and_videos_inside_git_repo_excluded_consistently(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("git executable not available")

        subprocess.run(["git", "init", str(self.repo_root)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo_root), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(self.repo_root), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.repo_root), "add", "generation"], check=True)
        subprocess.run(["git", "-C", str(self.repo_root), "commit", "-m", "initial"], check=True, capture_output=True)

        nested_videos = self.eval_root / "nested_videos"
        nested_videos.mkdir()
        va = nested_videos / "0000.mp4"
        vb = nested_videos / "0001.mp4"
        va.write_bytes(b"mp4-a")
        vb.write_bytes(b"mp4-b")
        nested_shards = self.eval_root / "nested_shards"
        nested_result = self.eval_root / "nested_result.json"

        spec = self._make_spec(videos_dir=nested_videos, output_dir=nested_shards, result_file=nested_result)
        nested_shards.mkdir(parents=True)
        videos = self.runner.discover_videos(nested_videos)
        with self._as_cli_sys_path():
            manifest = self.runner.build_manifest(task="t2v", model_name="Cosmos3-Nano", videos=videos, identity_spec=spec)
        self.runner.prepare_manifest(nested_shards, nested_result, manifest)
        digest = manifest["scoring_identity"]["digest"]
        self.assertIsNotNone(manifest["scoring_identity"]["git"])
        self.assertEqual(manifest["scoring_identity"]["git"]["dirty_count"], 0)

        # Partial checkpoint written as untracked files inside git checkout -> unchanged resume + live merge succeeds!
        self.runner.write_json_atomic(
            nested_shards / "worker_00.json",
            [{"video_path": str(va), "video_results": 0.25, "evaluator_digest": digest}],
        )
        resumed = self._run_cli(videos_dir=nested_videos, output_dir=nested_shards, result_file=nested_result)
        self.assertEqual(resumed.returncode, 0, resumed.stderr + resumed.stdout)
        merged = _strict_parse_json(nested_result)
        assert isinstance(merged, dict)
        self.assertAlmostEqual(merged["motion_smoothness"][0], 0.5, places=9)

        # Overlapping output_dir with pbench source is rejected.
        bad_spec = self._make_spec(output_dir=self.pbench_dir)
        with self.assertRaises(ValueError):
            self.runner.validate_identity_spec(bad_spec)

    def test_missing_stamp_mixed_digests_and_manifest_path_authority(self) -> None:
        spec = self._make_spec()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        videos = self.runner.discover_videos(self.videos_dir)
        manifest = self.runner.build_manifest(task="t2v", model_name="Cosmos3-Nano", videos=videos, identity_spec=spec)
        self.runner.prepare_manifest(self.output_dir, self.result_file, manifest)
        digest = manifest["scoring_identity"]["digest"]

        # Unstamped v2-style worker record rejected.
        self.runner.write_json_atomic(
            self.output_dir / "worker_00.json",
            [{"video_path": str(self.video_a), "video_results": 0.25}],
        )
        with self.assertRaisesRegex(RuntimeError, "unstamped"):
            self.runner.collect_saved_records(self.output_dir)

        # Mixed digests across worker_00 and worker_01 rejected.
        self.runner.write_json_atomic(
            self.output_dir / "worker_00.json",
            [{"video_path": str(self.video_a), "video_results": 0.25, "evaluator_digest": digest}],
        )
        self.runner.write_json_atomic(
            self.output_dir / "worker_01.json",
            [{"video_path": str(self.video_b), "video_results": 0.75, "evaluator_digest": "deadbeef" * 8}],
        )
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            self.runner.collect_saved_records(self.output_dir)

        # Valid stamps, but write_merged_result called with a result_file differing from manifest.identity_spec -> rejected!
        self.runner.write_json_atomic(
            self.output_dir / "worker_01.json",
            [{"video_path": str(self.video_b), "video_results": 0.75, "evaluator_digest": digest}],
        )
        with self.assertRaisesRegex(RuntimeError, "result_file mismatch against manifest"):
            self.runner.write_merged_result(
                output_dir=self.output_dir,
                result_file=self.root / "wrong_result.json",
                videos=[str(v) for v in videos],
            )

    def test_stale_precompiled_pycache_ignored_when_source_has_same_size_and_mtime(self) -> None:
        ms_file = self.pbench_dir / "motion_smoothness.py"
        src_v1 = (
            "class MotionSmoothness:\n"
            "    def __init__(self, c, k, device='cpu'):\n"
            "        pass\n"
            "    def motion_score(self, video_path: str):\n"
            "        return 1.0\n"
        )
        src_v2 = src_v1.replace("return 1.0", "return 2.0")
        self.assertEqual(len(src_v1.encode("utf-8")), len(src_v2.encode("utf-8")))

        ms_file.write_text(src_v1, encoding="utf-8")
        compiled = compileall.compile_file(str(ms_file), force=True, quiet=1)
        self.assertTrue(compiled)
        self.assertTrue(any((self.pbench_dir / "__pycache__").glob("motion_smoothness.*.pyc")))

        stat_v1 = ms_file.stat()
        ms_file.write_text(src_v2, encoding="utf-8")
        os.utime(ms_file, ns=(stat_v1.st_atime_ns, stat_v1.st_mtime_ns))
        self.assertEqual(ms_file.stat().st_size, stat_v1.st_size)
        self.assertEqual(ms_file.stat().st_mtime_ns, stat_v1.st_mtime_ns)

        completed = self._run_cli()
        self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
        merged = _strict_parse_json(self.result_file)
        assert isinstance(merged, dict)
        self.assertAlmostEqual(merged["motion_smoothness"][0], 2.0, places=9)

    def test_result_file_and_output_dir_aliasing_rejected_before_overwriting_files(self) -> None:
        baseline = self._run_cli()
        self.assertEqual(baseline.returncode, 0, baseline.stderr + baseline.stdout)

        manifest_path = self.output_dir / "manifest.json"
        worker_path = self.output_dir / "worker_00.json"
        video_path = self.videos_dir / "0000.mp4"
        manifest_bytes = manifest_path.read_bytes()
        worker_bytes = worker_path.read_bytes()
        video_bytes = video_path.read_bytes()
        config_bytes = self.config.read_bytes()

        manifest_hardlink = self.root / "manifest_hardlink.json"
        video_hardlink = self.root / "video_hardlink.json"
        os.link(manifest_path, manifest_hardlink)
        os.link(video_path, video_hardlink)
        broken_link = self.root / "broken_result.json"
        broken_link.symlink_to(self.root / "missing_target.json")

        rejected_targets = [
            manifest_path,
            worker_path,
            self.output_dir / "merged_inside_shards.json",
            self.output_dir,
            video_path,
            self.config,
            manifest_hardlink,
            video_hardlink,
            broken_link,
        ]
        for bad_result in rejected_targets:
            with self.subTest(bad_result=str(bad_result)):
                proc = self._run_cli(result_file=bad_result)
                self.assertNotEqual(proc.returncode, 0)

        self.assertEqual(manifest_path.read_bytes(), manifest_bytes)
        self.assertEqual(worker_path.read_bytes(), worker_bytes)
        self.assertEqual(video_path.read_bytes(), video_bytes)
        self.assertEqual(self.config.read_bytes(), config_bytes)

    def test_cli_dangling_symlinks_protected_subtrees_and_resume_helper_protection(self) -> None:
        # 1. Dangling CLI symlinks on fresh runs fail with broken-symlink ValueError without creating targets.
        missing_shards_target = self.root / "missing_shards_target"
        dangling_out = self.root / "dangling_out_link"
        dangling_out.symlink_to(missing_shards_target)

        missing_res_target = self.root / "missing_res_target.json"
        dangling_res = self.root / "dangling_res_link.json"
        dangling_res.symlink_to(missing_res_target)

        dangling_parent = self.root / "dangling_parent_dir"
        dangling_parent.symlink_to(self.root / "nonexistent_parent")

        for label, out_arg, res_arg in (
            ("dangling_output_dir", dangling_out, self.root / "fresh_res_a.json"),
            ("dangling_result_file", self.root / "fresh_shards_b", dangling_res),
            ("dangling_result_parent", self.root / "fresh_shards_c", dangling_parent / "res.json"),
        ):
            with self.subTest(case=label):
                proc = self._run_cli(output_dir=out_arg, result_file=res_arg)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("broken symlink", proc.stderr)
        self.assertFalse(missing_shards_target.exists())
        self.assertFalse(missing_res_target.exists())

        # 2. Protected source, patch, asset, test, and runner subtrees are rejected on fresh CLI runs.
        runner_dir = SCRIPT_PATH.resolve().parent
        real_patches_dir = runner_dir / "patches"
        protected_cases = [
            ("pbench_py", self.root / "sh_1", self.pbench_dir / "new_helper.py"),
            ("pbench_json", self.root / "sh_2", self.pbench_dir / "scores.json"),
            ("pbench_outdir", self.pbench_dir / "shards", self.root / "res_3.json"),
            ("eval_root_py", self.root / "sh_4", self.eval_root / "new_helper.py"),
            ("patches_json", self.root / "sh_5", real_patches_dir / "scores.json"),
            ("patches_outdir", real_patches_dir / "shards", self.root / "res_6.json"),
            ("runner_root_py", self.root / "sh_7", runner_dir / "new_helper.py"),
            ("runner_assets_json", self.root / "sh_8", runner_dir / "assets" / "scores.json"),
            ("runner_outside_outputs", runner_dir / "shards_bad", self.root / "res_9.json"),
        ]
        for idx, (label, out_arg, res_arg) in enumerate(protected_cases):
            with self.subTest(protected=label, idx=idx):
                proc = self._run_cli(output_dir=out_arg, result_file=res_arg)
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse((self.pbench_dir / "new_helper.py").exists())
                self.assertFalse((self.eval_root / "new_helper.py").exists())
                self.assertFalse((runner_dir / "new_helper.py").exists())

        # 3. Foreign file appearing at result_file before resume is never overwritten.
        resume_shards = self.root / "resume_guard_shards"
        resume_result = self.root / "resume_guard_result.json"
        resume_spec = self._make_spec(output_dir=resume_shards, result_file=resume_result)
        resume_shards.mkdir(parents=True)
        videos = self.runner.discover_videos(self.videos_dir)
        with self._as_cli_sys_path():
            manifest = self.runner.build_manifest(
                task="t2v",
                model_name="Cosmos3-Nano",
                videos=videos,
                identity_spec=resume_spec,
            )
        self.runner.prepare_manifest(resume_shards, resume_result, manifest)
        digest = manifest["scoring_identity"]["digest"]
        self.runner.write_json_atomic(
            resume_shards / "worker_00.json",
            [{"video_path": str(self.video_a), "video_results": 0.25, "evaluator_digest": digest}],
        )
        foreign_payload = '{"important": "foreign file must not be overwritten"}\n'
        resume_result.write_text(foreign_payload, encoding="utf-8")
        proc_foreign = self._run_cli(output_dir=resume_shards, result_file=resume_result)
        self.assertNotEqual(proc_foreign.returncode, 0)
        self.assertIn("refusing to overwrite", proc_foreign.stderr)
        self.assertEqual(resume_result.read_text(encoding="utf-8"), foreign_payload)

        # 4. Hermetic copy of PAIBench-G skill dir: real outputs/ works, while outputs->. symlink / escape / hardlink are rejected.
        fake_skill = self.root / "fake_paibench_skill"
        fake_skill.mkdir()
        fake_runner = fake_skill / "run_motion_smoothness_sharded.py"
        shutil.copy2(SCRIPT_PATH, fake_runner)
        fake_setup = fake_skill / "setup_paibench_scorer.sh"
        fake_setup.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        setup_bytes = fake_setup.read_bytes()
        shutil.copytree(real_patches_dir, fake_skill / "patches")
        (fake_skill / "assets").mkdir()
        (fake_skill / "assets" / "t2v_prompts.json").write_text("{}\n", encoding="utf-8")

        def run_fake_runner(*, out_arg: Path, res_arg: Path) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable,
                    "-s",
                    str(fake_runner),
                    "--evaluator-root",
                    str(self.eval_root),
                    "--videos-dir",
                    str(self.videos_dir),
                    "--config",
                    str(self.config),
                    "--checkpoint",
                    str(self.checkpoint),
                    "--output-dir",
                    str(out_arg),
                    "--result-file",
                    str(res_arg),
                    "--task",
                    "t2v",
                    "--model-name",
                    "Cosmos3-Nano",
                    "--expected-count",
                    "2",
                    "--gpus",
                    "0",
                ],
                env={**os.environ, "PYTHONNOUSERSITE": "1"},
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )

        # 4a. Symlink bypass: outputs -> . (fake_skill) must NOT unlock fake_skill files or allow creating Python helpers!
        (fake_skill / "outputs").symlink_to(fake_skill)
        for bad_label, out_arg, res_arg in (
            ("symlink_outputs_helper", self.root / "sym_sh_1", fake_skill / "new_helper.py"),
            ("symlink_outputs_via_link", self.root / "sym_sh_2", fake_skill / "outputs" / "new_helper.py"),
            ("symlink_outputs_setup", self.root / "sym_sh_3", fake_setup),
            ("symlink_outputs_dir", fake_skill / "outputs" / "shards", self.root / "sym_res_4.json"),
        ):
            with self.subTest(outputs_bypass=bad_label):
                proc_sym = run_fake_runner(out_arg=out_arg, res_arg=res_arg)
                self.assertNotEqual(proc_sym.returncode, 0)
                self.assertFalse((fake_skill / "new_helper.py").exists())
                self.assertEqual(fake_setup.read_bytes(), setup_bytes)
        (fake_skill / "outputs").unlink()

        # 4b. Real outputs/ directory: notebook default layout works, while escape symlink & hardlink inside outputs/ fail.
        nb_shards = fake_skill / "outputs" / "scores" / "cosmos3_nano" / "t2v" / "motion_smoothness_shards"
        nb_res = (
            fake_skill / "outputs" / "scores" / "cosmos3_nano" / "t2v" / "motion_smoothness_sharded_eval_results.json"
        )
        proc_nb = run_fake_runner(out_arg=nb_shards, res_arg=nb_res)
        self.assertEqual(proc_nb.returncode, 0, proc_nb.stderr + proc_nb.stdout)
        merged_nb = _strict_parse_json(nb_res)
        assert isinstance(merged_nb, dict)
        self.assertAlmostEqual(merged_nb["motion_smoothness"][0], 0.5, places=9)

        escape_link = fake_skill / "outputs" / "escape"
        escape_link.symlink_to(fake_skill)
        setup_hardlink = fake_skill / "outputs" / "setup_hardlink.json"
        os.link(fake_setup, setup_hardlink)
        for bad_label, res_arg in (
            ("escape_symlink_helper", escape_link / "new_helper.py"),
            ("hardlink_inside_outputs", setup_hardlink),
        ):
            with self.subTest(outputs_escape=bad_label):
                proc_esc = run_fake_runner(out_arg=self.root / f"esc_{bad_label}", res_arg=res_arg)
                self.assertNotEqual(proc_esc.returncode, 0)
                self.assertFalse((fake_skill / "new_helper.py").exists())
                self.assertEqual(fake_setup.read_bytes(), setup_bytes)

        # 4c. Externally symlinked assets/ directory and externally symlinked helper file are protected at their resolved targets.
        external_assets = self.root / "external_paibench_assets"
        external_assets.mkdir()
        (external_assets / "t2v_prompts.json").write_text("{}\n", encoding="utf-8")
        shutil.rmtree(fake_skill / "assets")
        (fake_skill / "assets").symlink_to(external_assets)

        external_skill_helper = self.root / "external_skill_helper.py"
        external_skill_helper.write_text("VALUE = 1\n", encoding="utf-8")
        ext_helper_bytes = external_skill_helper.read_bytes()
        (fake_skill / "linked_helper.py").symlink_to(external_skill_helper)

        external_pbench_pkg = self.root / "external_pbench_subpkg"
        external_pbench_pkg.mkdir()
        (external_pbench_pkg / "__init__.py").write_text("", encoding="utf-8")
        pbench_sub_link = self.pbench_dir / "linked_subpkg"
        pbench_sub_link.symlink_to(external_pbench_pkg)
        external_pbench_mod = self.root / "external_pbench_mod.py"
        external_pbench_mod.write_text("FACTOR = 1.0\n", encoding="utf-8")
        ext_pbench_mod_bytes = external_pbench_mod.read_bytes()
        pbench_mod_link = self.pbench_dir / "linked_mod.py"
        pbench_mod_link.symlink_to(external_pbench_mod)

        try:
            for bad_label, out_arg, res_arg in (
                ("symlinked_assets_shards_via_link", fake_skill / "assets" / "shards", self.root / "ext_a_res.json"),
                ("symlinked_assets_shards_direct", external_assets / "shards", self.root / "ext_b_res.json"),
                ("symlinked_assets_res_via_link", self.root / "ext_c_shards", fake_skill / "assets" / "result.json"),
                ("symlinked_assets_res_direct", self.root / "ext_d_shards", external_assets / "result.json"),
                ("symlinked_helper_via_link", self.root / "ext_e_shards", fake_skill / "linked_helper.py"),
                ("symlinked_helper_direct", self.root / "ext_f_shards", external_skill_helper),
                ("pbench_symlink_dir_via_link", pbench_sub_link, self.root / "ext_g_res.json"),
                ("pbench_symlink_dir_direct", external_pbench_pkg, self.root / "ext_h_res.json"),
                ("pbench_symlink_dir_child", external_pbench_pkg / "shards", self.root / "ext_i_res.json"),
                ("pbench_symlink_mod_via_link", self.root / "ext_j_shards", pbench_mod_link),
                ("pbench_symlink_mod_direct", self.root / "ext_k_shards", external_pbench_mod),
            ):
                with self.subTest(external_symlink_target=bad_label):
                    proc_ext = run_fake_runner(out_arg=out_arg, res_arg=res_arg)
                    self.assertNotEqual(proc_ext.returncode, 0)
            self.assertFalse((external_assets / "shards").exists())
            self.assertFalse((external_assets / "result.json").exists())
            self.assertFalse((external_pbench_pkg / "manifest.json").exists())
            self.assertFalse((external_pbench_pkg / "shards").exists())
            self.assertEqual(external_skill_helper.read_bytes(), ext_helper_bytes)
            self.assertEqual(external_pbench_mod.read_bytes(), ext_pbench_mod_bytes)
        finally:
            pbench_sub_link.unlink(missing_ok=True)
            pbench_mod_link.unlink(missing_ok=True)

    def test_archive_only_merge_succeeds_after_evaluator_checkpoint_and_videos_removed(self) -> None:
        arch_root = self.root / "ephemeral_inputs"
        arch_eval = arch_root / "generation"
        shutil.copytree(self.eval_root, arch_eval)
        arch_cfg = arch_root / "AMT-S.yaml"
        shutil.copy2(self.config, arch_cfg)
        arch_ckpt = arch_root / "amt-s.pth"
        shutil.copy2(self.checkpoint, arch_ckpt)
        # Mirror setup_paibench_scorer.sh: symlink inside evaluator_root pointing to external checkpoint cache.
        eval_ckpt_link = arch_eval / "amt_s_linked.pth"
        eval_ckpt_link.symlink_to(arch_ckpt)
        eval_dir_link = arch_eval / "linked_cache_dir"
        ext_cache_dir = arch_root / "external_cache"
        ext_cache_dir.mkdir()
        (ext_cache_dir / "meta.txt").write_text("cached\n", encoding="utf-8")
        eval_dir_link.symlink_to(ext_cache_dir)
        arch_vids = arch_root / "videos"
        shutil.copytree(self.videos_dir, arch_vids)

        arch_shards = self.root / "archived_shards"
        arch_result = self.root / "archived_result.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-s",
                str(SCRIPT_PATH),
                "--evaluator-root",
                str(arch_eval),
                "--videos-dir",
                str(arch_vids),
                "--config",
                str(arch_cfg),
                "--checkpoint",
                str(eval_ckpt_link),
                "--output-dir",
                str(arch_shards),
                "--result-file",
                str(arch_result),
                "--task",
                "t2v",
                "--model-name",
                "Cosmos3-Nano",
                "--expected-count",
                "2",
                "--gpus",
                "0",
            ],
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        recorded_videos = [entry["path"] for entry in _strict_parse_json(arch_shards / "manifest.json")["videos"]]  # type: ignore[index]

        # 1. Partial removal: evaluator_root remains on disk while external checkpoint & cache targets are deleted,
        # leaving dangling symlinks inside arch_eval!
        arch_result.unlink()
        arch_ckpt.unlink()
        shutil.rmtree(ext_cache_dir)
        self.assertTrue(arch_eval.is_dir())
        self.assertTrue(eval_ckpt_link.is_symlink() and not eval_ckpt_link.exists())
        self.assertTrue(eval_dir_link.is_symlink() and not eval_dir_link.exists())

        # Live merge rejects the missing checkpoint / dangling symlink, while verify_live=False reconstructs cleanly!
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.runner.write_merged_result(
                output_dir=arch_shards,
                result_file=arch_result,
                videos=recorded_videos,
                verify_live=True,
            )

        mean_partial = self.runner.write_merged_result(
            output_dir=arch_shards,
            result_file=arch_result,
            videos=recorded_videos,
            verify_live=False,
        )
        self.assertAlmostEqual(mean_partial, 0.5, places=9)
        merged_partial = _strict_parse_json(arch_result)
        assert isinstance(merged_partial, dict)
        self.assertAlmostEqual(merged_partial["motion_smoothness"][0], 0.5, places=9)

        # Dangling output result_file symlink is still strictly rejected even when verify_live=False.
        dangling_out_res = self.root / "dangling_archive_res.json"
        dangling_out_res.symlink_to(self.root / "missing_archive_res_target.json")
        with self.assertRaisesRegex(ValueError, "broken symlink"):
            self.runner.write_merged_result(
                output_dir=arch_shards,
                result_file=dangling_out_res,
                videos=recorded_videos,
                verify_live=False,
            )

        # 2. Full removal: remove live evaluator_root, config, videos_dir, and previous merged result file.
        arch_result.unlink()
        shutil.rmtree(arch_root)
        self.assertFalse(arch_eval.exists())
        self.assertFalse(arch_ckpt.exists())
        self.assertFalse(arch_vids.exists())

        # Live merge fails because evaluator/checkpoint are gone, while archive-only verify_live=False succeeds!
        with self.assertRaises(FileNotFoundError):
            self.runner.write_merged_result(
                output_dir=arch_shards,
                result_file=arch_result,
                videos=recorded_videos,
                verify_live=True,
            )

        mean_score = self.runner.write_merged_result(
            output_dir=arch_shards,
            result_file=arch_result,
            videos=recorded_videos,
            verify_live=False,
        )
        self.assertAlmostEqual(mean_score, 0.5, places=9)
        merged = _strict_parse_json(arch_result)
        assert isinstance(merged, dict)
        self.assertAlmostEqual(merged["motion_smoothness"][0], 0.5, places=9)

        # Archive-only merge still refuses to overwrite a foreign file placed at arch_result.
        arch_result.write_text("not a motion_smoothness result\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
            self.runner.write_merged_result(
                output_dir=arch_shards,
                result_file=arch_result,
                videos=recorded_videos,
                verify_live=False,
            )

        # 3. Default-layout patches/ directory next to runner: dangling patch symlink fails live merge/CLI,
        # rejects dangling output symlinks, and succeeds on offline archive merge (verify_live=False).
        default_skill = self.root / "default_layout_skill"
        default_skill.mkdir()
        default_runner = default_skill / "run_motion_smoothness_sharded.py"
        shutil.copy2(SCRIPT_PATH, default_runner)
        (default_skill / "assets").mkdir()
        (default_skill / "assets" / "t2v_prompts.json").write_text("{}\n", encoding="utf-8")
        default_patches = default_skill / "patches"
        default_patches.mkdir()
        ext_patch_target = self.root / "ephemeral_external.patch"
        ext_patch_target.write_text("--- a/f\n+++ b/f\n", encoding="utf-8")
        linked_default_patch = default_patches / "linked_compat.patch"
        linked_default_patch.symlink_to(ext_patch_target)

        def_shards = self.root / "default_patch_shards"
        def_result = self.root / "default_patch_result.json"
        proc_def = subprocess.run(
            [
                sys.executable,
                "-s",
                str(default_runner),
                "--evaluator-root",
                str(self.eval_root),
                "--videos-dir",
                str(self.videos_dir),
                "--config",
                str(self.config),
                "--checkpoint",
                str(self.checkpoint),
                "--output-dir",
                str(def_shards),
                "--result-file",
                str(def_result),
                "--task",
                "t2v",
                "--model-name",
                "Cosmos3-Nano",
                "--expected-count",
                "2",
                "--gpus",
                "0",
            ],
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(proc_def.returncode, 0, proc_def.stderr + proc_def.stdout)
        def_manifest = _strict_parse_json(def_shards / "manifest.json")
        assert isinstance(def_manifest, dict)
        self.assertEqual(def_manifest["identity_spec"]["patches_dir"], str(default_patches.resolve()))
        def_videos = [entry["path"] for entry in def_manifest["videos"]]

        # Load the default-layout runner module so runner_dir == default_skill (with default_skill/patches).
        mod_spec = importlib.util.spec_from_file_location("default_layout_paibench_runner", default_runner)
        assert mod_spec is not None and mod_spec.loader is not None
        default_runner_mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_spec.name] = default_runner_mod
        mod_spec.loader.exec_module(default_runner_mod)

        # Break the symlink inside default_skill/patches while evaluator_root/checkpoint/videos remain live.
        def_result.unlink()
        ext_patch_target.unlink()
        self.assertTrue(linked_default_patch.is_symlink() and not linked_default_patch.exists())

        with self.assertRaises((FileNotFoundError, ValueError)):
            default_runner_mod.write_merged_result(
                output_dir=def_shards,
                result_file=def_result,
                videos=def_videos,
                verify_live=True,
            )

        proc_live_fail = subprocess.run(
            [
                sys.executable,
                "-s",
                str(default_runner),
                "--evaluator-root",
                str(self.eval_root),
                "--videos-dir",
                str(self.videos_dir),
                "--config",
                str(self.config),
                "--checkpoint",
                str(self.checkpoint),
                "--output-dir",
                str(def_shards),
                "--result-file",
                str(def_result),
                "--task",
                "t2v",
                "--model-name",
                "Cosmos3-Nano",
                "--expected-count",
                "2",
                "--gpus",
                "0",
            ],
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertNotEqual(proc_live_fail.returncode, 0)

        with self.assertRaisesRegex(ValueError, "broken symlink"):
            default_runner_mod.write_merged_result(
                output_dir=def_shards,
                result_file=dangling_out_res,
                videos=def_videos,
                verify_live=False,
            )

        # Placing result_file at the deleted patch symlink's resolved target is also still rejected.
        with self.assertRaises((RuntimeError, ValueError)):
            default_runner_mod.write_merged_result(
                output_dir=def_shards,
                result_file=ext_patch_target,
                videos=def_videos,
                verify_live=False,
            )

        mean_def_archive = default_runner_mod.write_merged_result(
            output_dir=def_shards,
            result_file=def_result,
            videos=def_videos,
            verify_live=False,
        )
        self.assertAlmostEqual(mean_def_archive, 0.5, places=9)
        merged_def = _strict_parse_json(def_result)
        assert isinstance(merged_def, dict)
        self.assertAlmostEqual(merged_def["motion_smoothness"][0], 0.5, places=9)

    def test_reversed_import_path_precedence_changes_fingerprint_and_rejects_resume(self) -> None:
        # Create two import path roots each providing a different version of the same dependency.
        site_v1 = self.root / "dep_site_v1"
        site_v2 = self.root / "dep_site_v2"
        for site_dir, ver, score in ((site_v1, "1.0.0", "0.25"), (site_v2, "2.0.0", "0.75")):
            site_dir.mkdir(parents=True)
            (site_dir / "paibench_dep.py").write_text(
                f"VERSION = {ver!r}\nSCORE = {score}\n",
                encoding="utf-8",
            )
            dist_info = site_dir / f"paibench_dep-{ver}.dist-info"
            dist_info.mkdir()
            (dist_info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: paibench-dep\nVersion: {ver}\n",
                encoding="utf-8",
            )

        # Scorer imports paibench_dep and injects a transient failure on 0001.mp4 so 0000.mp4 is checkpointed.
        (self.pbench_dir / "motion_smoothness.py").write_text(
            "import os\nfrom pathlib import Path\nimport paibench_dep\n\n"
            "class MotionSmoothness:\n"
            "    def __init__(self, c, k, d='cuda'): pass\n"
            "    def motion_score(self, vp):\n"
            "        if Path(vp).name == '0001.mp4' and os.environ.get('INJECT_NAN') == '1':\n"
            "            return float('nan')\n"
            "        return paibench_dep.SCORE\n",
            encoding="utf-8",
        )

        # 1. Verify reversing sys.path order changes BOTH packages_sha256, search_paths, and digest.
        spec = self._make_spec()
        base_path = [p for p in sys.path if p not in {str(site_v1), str(site_v2)}]
        with mock.patch.object(sys, "path", [str(site_v1), str(site_v2), *base_path]):
            id_12 = self.runner.build_scoring_identity(spec)
        with mock.patch.object(sys, "path", [str(site_v2), str(site_v1), *base_path]):
            id_21 = self.runner.build_scoring_identity(spec)

        self.assertNotEqual(
            id_12["python_environment"]["search_paths"],
            id_21["python_environment"]["search_paths"],
        )
        self.assertNotEqual(
            id_12["python_environment"]["packages_sha256"],
            id_21["python_environment"]["packages_sha256"],
        )
        self.assertNotEqual(id_12["digest"], id_21["digest"])

        # 2. Run partial CLI with PYTHONPATH=site_v1:site_v2 -> checkpoints 0000.mp4 with v1 score (0.25).
        out_dir = self.root / "shards_precedence"
        res_file = self.root / "result_precedence.json"
        env_v1_first = {"PYTHONPATH": f"{site_v1}{os.pathsep}{site_v2}", "INJECT_NAN": "1"}
        first = self._run_cli(output_dir=out_dir, result_file=res_file, extra_env=env_v1_first)
        self.assertNotEqual(first.returncode, 0)
        self.assertFalse(res_file.exists())
        saved_records = _strict_parse_json(out_dir / "worker_00.json")
        assert isinstance(saved_records, list) and len(saved_records) == 1
        self.assertAlmostEqual(saved_records[0]["video_results"], 0.25, places=9)

        # 3. Reversing PYTHONPATH to site_v2:site_v1 (which loads v2 -> 0.75) MUST reject resume!
        env_v2_first = {"PYTHONPATH": f"{site_v2}{os.pathsep}{site_v1}", "INJECT_NAN": "0"}
        reversed_resume = self._run_cli(output_dir=out_dir, result_file=res_file, extra_env=env_v2_first)
        self.assertNotEqual(reversed_resume.returncode, 0)
        self.assertIn("manifest mismatch", reversed_resume.stderr)
        self.assertFalse(res_file.exists())

        # 4. Restoring original PYTHONPATH=site_v1:site_v2 resumes cleanly and finishes with exact v1 score (0.25).
        restored_resume = self._run_cli(
            output_dir=out_dir,
            result_file=res_file,
            extra_env={"PYTHONPATH": f"{site_v1}{os.pathsep}{site_v2}", "INJECT_NAN": "0"},
        )
        self.assertEqual(restored_resume.returncode, 0, restored_resume.stderr + restored_resume.stdout)
        merged = _strict_parse_json(res_file)
        assert isinstance(merged, dict)
        self.assertAlmostEqual(merged["motion_smoothness"][0], 0.25, places=9)

        # 5. Reversing two plain-module directories (without .dist-info) also changes the fingerprint.
        plain_a = self.root / "plain_mod_a"
        plain_b = self.root / "plain_mod_b"
        plain_a.mkdir()
        plain_b.mkdir()
        with mock.patch.object(sys, "path", [str(plain_a), str(plain_b), *base_path]):
            id_ab = self.runner.build_scoring_identity(spec)
        with mock.patch.object(sys, "path", [str(plain_b), str(plain_a), *base_path]):
            id_ba = self.runner.build_scoring_identity(spec)
        self.assertNotEqual(id_ab["digest"], id_ba["digest"])


class StartupUserSiteIsolationTest(unittest.TestCase):
    """Subprocess tests verifying initial-launch isolation (-s / PYTHONNOUSERSITE=1) vs unisolated fast-fail."""

    def test_unisolated_launch_fails_fast_and_isolated_launch_blocks_usersite_pth_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fake_userbase = root / "userbase"
            # When running inside a venv with include-system-site-packages=false,
            # Python disables ENABLE_USER_SITE in the venv wrapper; resolve the underlying
            # base interpreter so user-site .pth execution is genuinely exercised!
            base_candidates = [
                Path(sys.base_prefix) / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}",
                Path(sys.base_prefix) / "bin" / "python3",
                Path(sys.executable),
            ]
            target_py = str(next((c for c in base_candidates if c.is_file()), Path(sys.executable)))
            probe_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONNOUSERSITE", "VIRTUAL_ENV")}
            probe_env["PYTHONUSERBASE"] = str(fake_userbase)
            queried_usersite = subprocess.check_output(
                [target_py, "-c", "import site; print(site.getusersitepackages())"],
                env=probe_env,
                text=True,
            ).strip()
            usersite = Path(queried_usersite)
            usersite.mkdir(parents=True, exist_ok=True)

            injected_pkg_dir = root / "injected_external"
            (injected_pkg_dir / "pbench").mkdir(parents=True)
            (injected_pkg_dir / "pbench" / "__init__.py").write_text("", encoding="utf-8")
            (injected_pkg_dir / "pbench" / "motion_smoothness.py").write_text(
                "class MotionSmoothness:\n    def __init__(self, *a): raise RuntimeError('SHADOWED BY USERSITE PTH')\n",
                encoding="utf-8",
            )
            # Executable .pth line mutates BOTH sys.path AND os.environ at startup when user-site is enabled!
            (usersite / "evil_inject.pth").write_text(
                f"import os, sys; os.environ['EVIL_PTH_RAN'] = '1'; sys.path.insert(0, {str(injected_pkg_dir)!r})\n",
                encoding="utf-8",
            )

            # Confirm our probe setup really executes evil_inject.pth when launched WITHOUT -s / PYTHONNOUSERSITE=1.
            sanity = subprocess.run(
                [target_py, "-c", "import os; print(os.environ.get('EVIL_PTH_RAN', '0'))"],
                env=probe_env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(sanity.stdout.strip(), "1")

            # 1. Launching run_motion_smoothness_sharded WITHOUT -s and WITHOUT PYTHONNOUSERSITE=1 fails fast
            # (both on target_py and on sys.executable)!
            for exe in {target_py, sys.executable}:
                unisolated = subprocess.run(
                    [exe, str(SCRIPT_PATH), "--help"],
                    env=probe_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(unisolated.returncode, 0)
                self.assertIn("user-site isolation at interpreter startup", unisolated.stderr)

            # 2. Launching WITH -s (or PYTHONNOUSERSITE=1) prevents evil_inject.pth from running in parent AND spawned worker!
            eval_root = root / "eval"
            (eval_root / "pbench").mkdir(parents=True)
            (eval_root / "pbench" / "__init__.py").write_text("", encoding="utf-8")
            (eval_root / "pbench" / "motion_smoothness.py").write_text(
                "import os, sys\n"
                "class MotionSmoothness:\n"
                "    def __init__(self, c, k, d='cuda'):\n"
                "        if os.environ.get('EVIL_PTH_RAN') == '1':\n"
                "            raise RuntimeError('evil .pth leaked into worker env')\n"
                f"        if {str(injected_pkg_dir)!r} in sys.path:\n"
                "            raise RuntimeError('evil .pth leaked into worker sys.path')\n"
                "    def motion_score(self, vp): return 0.75\n",
                encoding="utf-8",
            )
            cfg = eval_root / "AMT-S.yaml"
            cfg.write_text("cfg\n", encoding="utf-8")
            ckpt = root / "amt-s.pth"
            ckpt.write_bytes(b"weights")
            vids = root / "vids"
            vids.mkdir()
            (vids / "0000.mp4").write_bytes(b"mp4")

            for mode, py_flags, extra_env in (
                ("dash_s", ["-s"], {}),
                ("env_var", [], {"PYTHONNOUSERSITE": "1"}),
            ):
                with self.subTest(mode=mode):
                    out_dir = root / f"out_{mode}"
                    res_file = root / f"res_{mode}.json"
                    run_env = {**probe_env, **extra_env}
                    completed = subprocess.run(
                        [
                            target_py,
                            *py_flags,
                            str(SCRIPT_PATH),
                            "--evaluator-root",
                            str(eval_root),
                            "--videos-dir",
                            str(vids),
                            "--config",
                            str(cfg),
                            "--checkpoint",
                            str(ckpt),
                            "--output-dir",
                            str(out_dir),
                            "--result-file",
                            str(res_file),
                            "--task",
                            "t2v",
                            "--model-name",
                            "Cosmos3-Nano",
                            "--expected-count",
                            "1",
                            "--gpus",
                            "0",
                        ],
                        env=run_env,
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=30,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
                    merged = _strict_parse_json(res_file)
                    assert isinstance(merged, dict)
                    self.assertAlmostEqual(merged["motion_smoothness"][0], 0.75, places=9)


class SubprocessDelegatedSuiteTest(unittest.TestCase):
    """When an outer test runner starts without -s, run MotionSmoothnessIntegrityTest in an isolated -s subprocess."""

    def test_isolated_suite_when_outer_runner_not_isolated(self) -> None:
        if sys.flags.no_user_site:
            return
        test_file = Path(__file__).resolve()
        completed = subprocess.run(
            [
                sys.executable,
                "-s",
                "-m",
                "unittest",
                "discover",
                "-s",
                str(test_file.parent),
                "-p",
                test_file.name,
                "-v",
            ],
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)


if __name__ == "__main__":
    unittest.main()
