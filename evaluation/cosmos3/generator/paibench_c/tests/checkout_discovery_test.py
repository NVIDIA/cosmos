# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise launcher checkout discovery across Framework, relocated Cosmos, and standalone layouts."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "run_paibench_c.sh"
_UV_SENTINEL_EXIT = 42


def _make_framework_checkout(path: Path) -> Path:
    (path / "cosmos_framework").mkdir(parents=True, exist_ok=True)
    (path / "cosmos_framework" / "__init__.py").write_text("", encoding="utf-8")
    (path / "pyproject.toml").write_text('[project]\nname = "cosmos-framework"\n', encoding="utf-8")
    return path.resolve()


def _make_git_framework_origin(path: Path) -> Path:
    _make_framework_checkout(path)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "--no-gpg-sign", "-q", "-m", "init"], check=True)
    return path.resolve()


def _install_launcher(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    launcher = dest_dir / "run_paibench_c.sh"
    shutil.copy2(LAUNCHER, launcher)
    launcher.chmod(0o755)
    return launcher


class CheckoutDiscoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.stub_bin = self.root / "stub-bin"
        self.stub_bin.mkdir()
        self.uv_log = self.root / "uv-sync-args.txt"
        uv_stub = self.stub_bin / "uv"
        uv_stub.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ "${1:-}" == "--version" ]]; then\n'
            '  echo "uv 0.11.29 (stub)"\n'
            "  exit 0\n"
            "fi\n"
            'if [[ "${1:-}" == "sync" ]]; then\n'
            '  printf "%s\\n" "$@" > "$UV_SYNC_ARGS_LOG"\n'
            f"  exit {_UV_SENTINEL_EXIT}\n"
            "fi\n"
            "exit 99\n",
            encoding="utf-8",
        )
        uv_stub.chmod(0o755)

    def _run_launcher(
        self,
        launcher: Path,
        *,
        cwd: Path,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], str | None]:
        if self.uv_log.exists():
            self.uv_log.unlink()
        env = {
            **os.environ,
            "PATH": f"{self.stub_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "UV_SYNC_ARGS_LOG": str(self.uv_log),
            "COSMOS3_UV_ENV": str(self.root / "missing-cosmos3-venv"),
            "PAIBENCH_UV_ENV": str(self.root / "missing-eval-venv"),
            "COSMOS3_CACHE_ROOT": str(self.root / "cache"),
            "PAIBENCH_C_OUTPUT_ROOT": str(self.root / "outputs"),
            "COSMOS3_GIT_URL": "file:///nonexistent-cosmos-framework-origin",
            "SKIP_INSTALL": "0",
            "SKIP_EVAL": "1",
            "SKIP_GEN": "1",
        }
        env.pop("COSMOS3_REPO", None)
        env.pop("UV_PROJECT_ENVIRONMENT", None)
        if extra_env:
            env.update(extra_env)

        proc = subprocess.run(
            ["bash", str(launcher)],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        synced_dir: str | None = None
        if self.uv_log.is_file():
            args = self.uv_log.read_text(encoding="utf-8").splitlines()
            if "--directory" in args:
                idx = args.index("--directory")
                if idx + 1 < len(args):
                    synced_dir = args[idx + 1]
        return proc, synced_dir

    def test_current_framework_layout_default_and_overrides(self):
        fw = _make_framework_checkout(self.root / "fw")
        (fw / ".agents" / "skills" / "cookbooks" / "cosmos3").mkdir(parents=True)
        launcher = _install_launcher(fw / ".agents" / "skills" / "evaluation" / "cosmos3" / "generator" / "paibench_c")
        alt_fw = _make_framework_checkout(self.root / "alt-fw")
        caller = self.root / "caller"
        caller.mkdir()

        # Default discovery reuses outer Framework checkout despite nested cookbooks/cosmos3.
        proc, synced = self._run_launcher(launcher, cwd=caller, extra_env={"CDPATH": str(self.root)})
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(fw))

        # Absolute and relative COSMOS3_REPO overrides take precedence.
        proc, synced = self._run_launcher(launcher, cwd=caller, extra_env={"COSMOS3_REPO": str(alt_fw)})
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(alt_fw))

        proc, synced = self._run_launcher(launcher, cwd=caller, extra_env={"COSMOS3_REPO": "../alt-fw/"})
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(alt_fw))

        # Invoking via symlinked script still resolves outer Framework checkout.
        sym_launcher = caller / "run_paibench_c.sh"
        sym_launcher.symlink_to(launcher)
        proc, synced = self._run_launcher(sym_launcher, cwd=caller)
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(fw))

    def test_relocated_top_level_evaluation_layout_honors_overrides_and_defaults(self):
        external_fw = _make_framework_checkout(self.root / "external-fw")
        git_origin = _make_git_framework_origin(self.root / "origin-fw")

        for with_cookbook_md in (False, True):
            with self.subTest(with_cookbook_md=with_cookbook_md):
                cosmos = self.root / f"cosmos-eval-{int(with_cookbook_md)}"
                if with_cookbook_md:
                    cosmos.mkdir(parents=True, exist_ok=True)
                    (cosmos / "COOKBOOK.md").write_text("# Cookbook\n", encoding="utf-8")
                launcher = _install_launcher(cosmos / "evaluation" / "cosmos3" / "generator" / "paibench_c")

                # Explicit absolute and relative overrides succeed before any default clone.
                proc, synced = self._run_launcher(
                    launcher,
                    cwd=cosmos,
                    extra_env={"COSMOS3_REPO": str(external_fw)},
                )
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertEqual(synced, str(external_fw))
                self.assertIn(f"COSMOS_ROOT={cosmos}", proc.stdout)

                proc, synced = self._run_launcher(
                    launcher,
                    cwd=cosmos,
                    extra_env={"COSMOS3_REPO": "../external-fw"},
                )
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertEqual(synced, str(external_fw))

                # Without COSMOS3_REPO, clones to <cosmos>/packages/cosmos-framework and reuses it.
                proc, synced = self._run_launcher(
                    launcher,
                    cwd=cosmos,
                    extra_env={"COSMOS3_GIT_URL": str(git_origin)},
                )
                expected_pkg = (cosmos / "packages" / "cosmos-framework").resolve()
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertEqual(synced, str(expected_pkg))
                self.assertTrue((expected_pkg / "cosmos_framework").is_dir())

    def test_relocated_skills_evaluation_layouts_anchor_cosmos_root_and_honor_overrides(self):
        external_fw = _make_framework_checkout(self.root / "external-fw")
        layouts = (
            ("skills", Path("skills/evaluation/cosmos3/generator/paibench_c"), False),
            ("agents-skills", Path(".agents/skills/evaluation/cosmos3/generator/paibench_c"), True),
            ("claude-skills", Path(".claude/skills/evaluation/cosmos3/generator/paibench_c"), False),
        )

        for name, rel_path, add_nested_legacy_cookbooks in layouts:
            with self.subTest(layout=name):
                cosmos = self.root / f"cosmos-{name}"
                launcher = _install_launcher(cosmos / rel_path)
                if add_nested_legacy_cookbooks:
                    (cosmos / ".agents" / "skills" / "cookbooks" / "cosmos3").mkdir(parents=True)

                # Explicit absolute and relative overrides succeed.
                proc, synced = self._run_launcher(
                    launcher,
                    cwd=cosmos,
                    extra_env={"COSMOS3_REPO": str(external_fw)},
                )
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertEqual(synced, str(external_fw))
                self.assertIn(f"COSMOS_ROOT={cosmos}", proc.stdout)

                proc, synced = self._run_launcher(
                    launcher,
                    cwd=cosmos,
                    extra_env={"COSMOS3_REPO": "../external-fw"},
                )
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertEqual(synced, str(external_fw))

                # Default discovery finds <cosmos>/packages/cosmos-framework (NOT <cosmos>/skills/packages/...).
                nested_pkg = _make_framework_checkout(cosmos / "packages" / "cosmos-framework")
                proc, synced = self._run_launcher(launcher, cwd=cosmos)
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertEqual(synced, str(nested_pkg))

        # Symlinked .agents/skills/evaluation -> ../../skills/evaluation (matching Cosmos #408 layout).
        cosmos_sym = self.root / "cosmos-skills-symlink"
        (cosmos_sym / "COOKBOOK.md").parent.mkdir(parents=True, exist_ok=True)
        (cosmos_sym / "COOKBOOK.md").write_text("# Cookbook\n", encoding="utf-8")
        _install_launcher(cosmos_sym / "skills" / "evaluation" / "cosmos3" / "generator" / "paibench_c")
        (cosmos_sym / ".agents" / "skills").mkdir(parents=True)
        (cosmos_sym / ".agents" / "skills" / "evaluation").symlink_to(Path("../../skills/evaluation"))
        sym_entry = (
            cosmos_sym
            / ".agents"
            / "skills"
            / "evaluation"
            / "cosmos3"
            / "generator"
            / "paibench_c"
            / "run_paibench_c.sh"
        )
        proc, synced = self._run_launcher(
            sym_entry,
            cwd=cosmos_sym,
            extra_env={"COSMOS3_REPO": str(external_fw)},
        )
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(external_fw))
        self.assertIn(f"COSMOS_ROOT={cosmos_sym}", proc.stdout)

    def test_standalone_directory_without_repo_markers_honors_override_and_fallback(self):
        external_fw = _make_framework_checkout(self.root / "external-fw")
        standalone = self.root / "standalone-paibench-c"
        launcher = _install_launcher(standalone)

        proc, synced = self._run_launcher(
            launcher,
            cwd=standalone,
            extra_env={"COSMOS3_REPO": "../external-fw"},
        )
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(external_fw))
        self.assertIn(f"COSMOS_ROOT={standalone}", proc.stdout)

        nested_fw = _make_framework_checkout(standalone / "packages" / "cosmos-framework")
        proc, synced = self._run_launcher(launcher, cwd=standalone)
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(nested_fw))

    def test_physical_override_resolution_and_invalid_repo_rejection(self):
        fw = _make_framework_checkout(self.root / "fw")
        launcher = _install_launcher(fw / ".agents" / "skills" / "evaluation" / "cosmos3" / "generator" / "paibench_c")
        area = self.root / "area"
        sub = area / "sub"
        sub.mkdir(parents=True)
        sibling = _make_framework_checkout(area / "sibling-fw")
        sym = self.root / "sym-sub"
        sym.symlink_to(sub)

        # Symlink + ".." resolves to the physical sibling checkout.
        proc, synced = self._run_launcher(
            launcher,
            cwd=self.root,
            extra_env={"COSMOS3_REPO": "sym-sub/../sibling-fw/"},
        )
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(sibling))

        # Literal "-" relative directory is anchored with "./".
        dash_dir = _make_framework_checkout(self.root / "-")
        proc, synced = self._run_launcher(
            launcher,
            cwd=self.root,
            extra_env={"COSMOS3_REPO": "-"},
        )
        self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
        self.assertEqual(synced, str(dash_dir))

        # Dangling symlink and non-framework directories are rejected.
        dangling = self.root / "dangling-fw"
        dangling.symlink_to(self.root / "does-not-exist")
        proc, synced = self._run_launcher(
            launcher,
            cwd=self.root,
            extra_env={"COSMOS3_REPO": str(dangling)},
        )
        self.assertNotEqual(proc.returncode, _UV_SENTINEL_EXIT)
        self.assertIn("not a Cosmos Framework checkout", proc.stderr)
        self.assertIsNone(synced)

        non_fw = self.root / "not-a-fw"
        non_fw.mkdir()
        proc, synced = self._run_launcher(
            launcher,
            cwd=self.root,
            extra_env={"COSMOS3_REPO": str(non_fw)},
        )
        self.assertNotEqual(proc.returncode, _UV_SENTINEL_EXIT)
        self.assertIn("not a Cosmos Framework checkout", proc.stderr)
        self.assertIsNone(synced)

    def test_unrelated_outer_skills_or_legacy_markers_do_not_hijack_inner_recipe_root(self):
        workspace = self.root / "workspace"
        (workspace / ".agents" / "skills" / "evaluation" / "cosmos3").mkdir(parents=True)
        (workspace / "cookbooks" / "cosmos3").mkdir(parents=True)
        _make_framework_checkout(workspace / "packages" / "cosmos-framework")

        cases = (
            ("inner-legacy", Path("cookbooks/cosmos3/paibench_c"), True),
            ("inner-top-level-eval", Path("evaluation/cosmos3/generator/paibench_c"), False),
            ("inner-skills-eval", Path("skills/evaluation/cosmos3/generator/paibench_c"), False),
        )
        for name, rel_launcher, create_legacy_dir in cases:
            with self.subTest(case=name):
                inner = workspace / name
                if create_legacy_dir:
                    (inner / "cookbooks" / "cosmos3").mkdir(parents=True, exist_ok=True)
                inner_fw = _make_framework_checkout(inner / "packages" / "cosmos-framework")
                launcher = _install_launcher(inner / rel_launcher)

                proc, synced = self._run_launcher(launcher, cwd=inner)
                self.assertEqual(proc.returncode, _UV_SENTINEL_EXIT, proc.stdout + proc.stderr)
                self.assertIn(f"COSMOS_ROOT={inner}", proc.stdout)
                self.assertEqual(synced, str(inner_fw))


if __name__ == "__main__":
    unittest.main()
