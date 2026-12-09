#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run PAIBench AMT motion smoothness without a distributed process group."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as importlib_metadata
import json
import math
import multiprocessing as mp
import os
import queue
import re
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

RUNNER_VERSION = 3
_HASH_CHUNK_BYTES = 1024 * 1024
_PRUNED_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".hf_cache",
        ".vbench_cache",
        "models",
    }
)
_PRUNED_FILE_NAMES = frozenset({"paibench_scorer_install.log"})
_PRUNED_FILE_SUFFIXES = (".pyc", ".pyo")
_WORKER_SHARD_RE = re.compile(r"^worker_\d+\.json$")
_CANONICAL_NAME_RE = re.compile(r"[-_.]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator-root", type=Path, required=True)
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    parser.add_argument("--task", choices=("t2v", "i2v"), required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def require_isolated_startup() -> None:
    """Require Python to have started with user-site disabled (-s or PYTHONNOUSERSITE=1)."""
    if not sys.flags.no_user_site:
        raise RuntimeError(
            "run_motion_smoothness_sharded requires user-site isolation at interpreter startup; "
            "launch Python with -s or PYTHONNOUSERSITE=1"
        )
    os.environ["PYTHONNOUSERSITE"] = "1"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_size: int = _HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256_bytes(encoded)


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON token {token!r} is not allowed")


def strict_json_loads(text: str, *, source: Path | str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_nonfinite_json_constant)
    except ValueError as exc:
        raise ValueError(f"invalid or non-strict JSON in {source}: {exc}") from exc


def parse_finite_score(raw: object, *, context: str) -> float:
    if isinstance(raw, bool):
        raise TypeError(f"boolean is not a valid motion_smoothness score for {context}: {raw!r}")
    score = float(raw)  # type: ignore[arg-type]
    if not math.isfinite(score):
        raise ValueError(f"non-finite motion_smoothness score for {context}: {raw!r}")
    return score


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _overlaps_tree(path_a: Path, path_b: Path) -> bool:
    return path_a == path_b or _is_relative_to(path_a, path_b) or _is_relative_to(path_b, path_a)


def _resolve_checked_path(raw_path: Path, label: str) -> Path:
    expanded = raw_path.expanduser()
    for candidate in (expanded, *expanded.parents):
        if candidate.is_symlink() and not candidate.exists():
            raise ValueError(f"{label} contains a broken symlink: {candidate}")
    return expanded.resolve()


def _is_checkpoint_artifact_name(name: str) -> bool:
    if name == "manifest.json" or _WORKER_SHARD_RE.match(name):
        return True
    return name.startswith(".") and name.endswith(".tmp")


@dataclass(frozen=True)
class ScoringIdentitySpec:
    evaluator_root: Path
    config: Path
    checkpoint: Path
    videos_dir: Path
    output_dir: Path
    result_file: Path
    patches_dir: Path | None = None

    @classmethod
    def from_paths(
        cls,
        *,
        evaluator_root: Path,
        config: Path,
        checkpoint: Path,
        videos_dir: Path,
        output_dir: Path,
        result_file: Path,
        patches_dir: Path | None = None,
    ) -> ScoringIdentitySpec:
        default_patches = Path(__file__).resolve().parent / "patches"
        if _is_checkpoint_artifact_name(result_file.name):
            raise ValueError(f"--result-file ({result_file}) uses reserved checkpoint filename {result_file.name!r}")
        resolved_evaluator_root = _resolve_checked_path(evaluator_root, "--evaluator-root")
        resolved_config = _resolve_checked_path(config, "--config")
        resolved_checkpoint = _resolve_checked_path(checkpoint, "--checkpoint")
        resolved_videos_dir = _resolve_checked_path(videos_dir, "--videos-dir")
        resolved_output_dir = _resolve_checked_path(output_dir, "--output-dir")
        resolved_result_file = _resolve_checked_path(result_file, "--result-file")
        resolved_patches: Path | None
        if patches_dir is not None:
            resolved_patches = _resolve_checked_path(patches_dir, "patches_dir")
        elif default_patches.exists() or default_patches.is_symlink():
            resolved_default_patches = _resolve_checked_path(default_patches, "default patches directory")
            resolved_patches = resolved_default_patches if resolved_default_patches.is_dir() else None
        else:
            resolved_patches = None
        return cls(
            evaluator_root=resolved_evaluator_root,
            config=resolved_config,
            checkpoint=resolved_checkpoint,
            videos_dir=resolved_videos_dir,
            output_dir=resolved_output_dir,
            result_file=resolved_result_file,
            patches_dir=resolved_patches,
        )

    @property
    def exclude_paths(self) -> tuple[Path, Path, Path]:
        return (self.output_dir, self.result_file, self.videos_dir)

    def to_dict(self) -> dict[str, str | None]:
        return {
            "evaluator_root": str(self.evaluator_root),
            "config": str(self.config),
            "checkpoint": str(self.checkpoint),
            "videos_dir": str(self.videos_dir),
            "output_dir": str(self.output_dir),
            "result_file": str(self.result_file),
            "patches_dir": str(self.patches_dir) if self.patches_dir is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: object) -> ScoringIdentitySpec:
        if not isinstance(payload, dict):
            raise ValueError("identity_spec in manifest must be a JSON object")
        required = ("evaluator_root", "config", "checkpoint", "videos_dir", "output_dir", "result_file")
        for key in required:
            val = payload.get(key)
            if not isinstance(val, str) or not val:
                raise ValueError(f"identity_spec.{key} must be a non-empty path string")
        raw_patches = payload.get("patches_dir")
        if raw_patches is not None and (not isinstance(raw_patches, str) or not raw_patches):
            raise ValueError("identity_spec.patches_dir must be null or a non-empty path string")
        return cls(
            evaluator_root=Path(payload["evaluator_root"]).resolve(),
            config=Path(payload["config"]).resolve(),
            checkpoint=Path(payload["checkpoint"]).resolve(),
            videos_dir=Path(payload["videos_dir"]).resolve(),
            output_dir=Path(payload["output_dir"]).resolve(),
            result_file=Path(payload["result_file"]).resolve(),
            patches_dir=Path(raw_patches).resolve() if raw_patches is not None else None,
        )


def _resolve_target_for_protection(raw_path: Path, label: str, *, allow_dangling: bool = False) -> Path:
    if not allow_dangling:
        return _resolve_checked_path(raw_path, label)
    return raw_path.expanduser().resolve()


def _collect_protected_tree_targets(
    root_dir: Path,
    *,
    skip_slot_names: frozenset[str] = frozenset(),
    prune_hidden_dirs: bool = False,
    lexical_exclude_paths: tuple[Path, ...] = (),
    canonical_exclude_paths: tuple[Path, ...] = (),
    allow_dangling_symlinks: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Collect lexical and symlink-resolved protected subdirectories and files under root_dir."""
    subtrees: list[Path] = []
    files: list[Path] = []
    if not root_dir.is_dir():
        return subtrees, files

    pending_roots: list[tuple[Path, bool]] = [(root_dir, True)]
    visited_dirs: set[Path] = set()
    while pending_roots:
        walk_root, is_primary = pending_roots.pop()
        real_walk_root = walk_root.resolve()
        if real_walk_root in visited_dirs:
            continue
        visited_dirs.add(real_walk_root)

        for current_root, dirnames, filenames in os.walk(walk_root, topdown=True, followlinks=False):
            current_path = Path(current_root)
            kept_dirs: list[str] = []
            for dname in dirnames:
                dpath = current_path / dname
                if is_primary and current_path == root_dir and dname in skip_slot_names:
                    # Output/scorer slots are never source subtrees; skip walking them whether dir or symlink.
                    continue
                if prune_hidden_dirs and _is_pruned_dir_name(dname):
                    continue
                if any(dpath == ex for ex in lexical_exclude_paths):
                    continue
                if any(dpath == ex or dpath.expanduser().resolve() == ex for ex in canonical_exclude_paths):
                    continue
                subtrees.append(dpath)
                if dpath.is_symlink():
                    resolved_target = _resolve_target_for_protection(
                        dpath,
                        f"protected symlink {dpath}",
                        allow_dangling=allow_dangling_symlinks,
                    )
                    if resolved_target.is_dir():
                        subtrees.append(resolved_target)
                        pending_roots.append((resolved_target, False))
                    elif resolved_target.exists():
                        files.append(resolved_target)
                    else:
                        subtrees.append(resolved_target)
                        files.append(resolved_target)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in filenames:
                fpath = current_path / fname
                if is_primary and current_path == root_dir and fname in skip_slot_names:
                    continue
                if any(fpath == ex for ex in lexical_exclude_paths):
                    continue
                if any(fpath == ex or fpath.expanduser().resolve() == ex for ex in canonical_exclude_paths):
                    continue
                if prune_hidden_dirs and _is_pruned_file_name(fname, parent=current_path):
                    continue
                files.append(fpath)
                if fpath.is_symlink():
                    resolved_target = (
                        _resolve_checked_path(fpath, f"protected symlink {fpath}")
                        if not allow_dangling_symlinks
                        else _resolve_target_for_protection(fpath, f"protected symlink {fpath}", allow_dangling=True)
                    )
                    if resolved_target.is_dir():
                        subtrees.append(resolved_target)
                        pending_roots.append((resolved_target, False))
                    elif resolved_target.exists():
                        files.append(resolved_target)
                    else:
                        subtrees.append(resolved_target)
                        files.append(resolved_target)
    return subtrees, files


def validate_output_destinations(spec: ScoringIdentitySpec, *, allow_unavailable_inputs: bool = False) -> None:
    """Validate output_dir and result_file safety without requiring live evaluator/input paths to exist."""
    if spec.output_dir == spec.result_file:
        raise ValueError(f"--output-dir and --result-file must differ: {spec.output_dir}")
    if _is_relative_to(spec.result_file, spec.output_dir) or _is_relative_to(spec.output_dir, spec.result_file):
        raise ValueError(
            f"--result-file ({spec.result_file}) and --output-dir ({spec.output_dir}) must not contain one another"
        )
    if _is_checkpoint_artifact_name(spec.result_file.name):
        raise ValueError(
            f"--result-file ({spec.result_file}) uses reserved checkpoint filename {spec.result_file.name!r}"
        )
    if spec.result_file.exists() and spec.result_file.is_dir():
        raise ValueError(f"--result-file ({spec.result_file}) points to an existing directory")
    if _is_relative_to(spec.result_file, spec.videos_dir):
        raise ValueError(
            f"--result-file ({spec.result_file}) must not be placed inside --videos-dir ({spec.videos_dir})"
        )

    runner_script = Path(__file__).resolve()
    runner_dir = runner_script.parent
    raw_pbench = spec.evaluator_root / "pbench"
    pbench_dir = (
        _resolve_target_for_protection(raw_pbench, "evaluator pbench", allow_dangling=allow_unavailable_inputs)
        if (raw_pbench.exists() or raw_pbench.is_symlink())
        else raw_pbench
    )

    configured_patch_excludes = (spec.patches_dir,) if spec.patches_dir is not None else ()
    skill_subtrees, skill_files = _collect_protected_tree_targets(
        runner_dir,
        skip_slot_names=frozenset({"outputs", "scorers", "physical-ai-bench-generation"}),
        prune_hidden_dirs=True,
        canonical_exclude_paths=configured_patch_excludes,
        allow_dangling_symlinks=False,
    )
    patch_subtrees, patch_files = (
        _collect_protected_tree_targets(
            spec.patches_dir,
            prune_hidden_dirs=True,
            allow_dangling_symlinks=allow_unavailable_inputs,
        )
        if spec.patches_dir is not None
        else ([], [])
    )
    eval_subtrees, eval_files = _collect_protected_tree_targets(
        spec.evaluator_root,
        prune_hidden_dirs=True,
        lexical_exclude_paths=spec.exclude_paths,
        canonical_exclude_paths=configured_patch_excludes,
        allow_dangling_symlinks=allow_unavailable_inputs,
    )

    protected_targets: list[tuple[str, Path]] = [
        ("evaluator root", spec.evaluator_root),
        ("videos directory", spec.videos_dir),
        ("AMT config", spec.config),
        ("AMT checkpoint", spec.checkpoint),
        ("runner script", runner_script),
        *(("PAIBench-G skill file", f) for f in skill_files),
        *(("patch file", f) for f in patch_files),
        *(("evaluator file", f) for f in eval_files),
    ]
    env_patch_raw = os.environ.get("PAIBENCH_COMPAT_PATCH", "").strip()
    if env_patch_raw:
        protected_targets.append(
            (
                "PAIBENCH_COMPAT_PATCH",
                _resolve_target_for_protection(
                    Path(env_patch_raw),
                    "PAIBENCH_COMPAT_PATCH",
                    allow_dangling=allow_unavailable_inputs,
                ),
            )
        )

    for label, target in protected_targets:
        if spec.output_dir == target or _is_relative_to(target, spec.output_dir):
            raise ValueError(f"--output-dir ({spec.output_dir}) cannot equal or contain {label} ({target})")
        if spec.result_file == target or _is_relative_to(target, spec.result_file):
            raise ValueError(f"--result-file ({spec.result_file}) cannot equal or contain {label} ({target})")
        if spec.result_file.exists() and target.exists() and os.path.samefile(spec.result_file, target):
            raise ValueError(f"--result-file ({spec.result_file}) aliases {label} ({target})")

    # Reject destinations anywhere inside protected source, patch, asset, or test subtrees (lexical and resolved).
    protected_subtrees: list[tuple[str, Path]] = [
        ("evaluator pbench source", raw_pbench),
        ("evaluator pbench source", pbench_dir),
        ("videos directory", spec.videos_dir),
        ("PAIBench-G assets directory", runner_dir / "assets"),
        ("PAIBench-G patches slot", runner_dir / "patches"),
        ("PAIBench-G tests directory", runner_dir / "tests"),
        *(("PAIBench-G skill subtree", d) for d in skill_subtrees),
        *(("patches subtree", d) for d in patch_subtrees),
        *(
            ("evaluator symlinked subtree", d)
            for d in eval_subtrees
            if d.is_symlink() or not _is_relative_to(d, spec.evaluator_root)
        ),
    ]
    if spec.patches_dir is not None:
        protected_subtrees.append(("patches directory", spec.patches_dir))

    for label, subtree in protected_subtrees:
        if _overlaps_tree(spec.output_dir, subtree):
            raise ValueError(f"--output-dir ({spec.output_dir}) must not overlap {label} ({subtree})")
        if _overlaps_tree(spec.result_file, subtree):
            raise ValueError(f"--result-file ({spec.result_file}) must not overlap {label} ({subtree})")

    # Inside the PAIBench-G skill directory, only allow a lexical non-symlink outputs/ directory
    # (or an evaluator_root cloned under a lexical non-symlink scorers/ directory).
    runner_outputs_dir = runner_dir / "outputs"
    runner_scorers_dir = runner_dir / "scorers"
    outputs_dir_usable = not runner_outputs_dir.is_symlink()
    scorers_dir_usable = (
        not runner_scorers_dir.is_symlink()
        and spec.evaluator_root != runner_scorers_dir
        and _is_relative_to(spec.evaluator_root, runner_scorers_dir)
    )
    for flag, candidate in (("--output-dir", spec.output_dir), ("--result-file", spec.result_file)):
        if candidate == runner_dir or _is_relative_to(runner_dir, candidate):
            raise ValueError(f"{flag} ({candidate}) must not equal or contain {runner_dir}")
        if _is_relative_to(candidate, runner_dir) and not (
            (outputs_dir_usable and candidate != runner_outputs_dir and _is_relative_to(candidate, runner_outputs_dir))
            or (scorers_dir_usable and _is_relative_to(candidate, spec.evaluator_root))
        ):
            raise ValueError(
                f"{flag} ({candidate}) inside {runner_dir} must live under a real {runner_outputs_dir} directory "
                "so scorer scripts, patches, and assets are protected"
            )

    if spec.result_file.exists():
        if spec.output_dir.exists():
            for artifact in spec.output_dir.iterdir():
                if artifact.exists() and os.path.samefile(spec.result_file, artifact):
                    raise ValueError(f"--result-file ({spec.result_file}) aliases checkpoint artifact {artifact}")
        if spec.videos_dir.is_dir():
            for vid in spec.videos_dir.iterdir():
                if vid.exists() and os.path.samefile(spec.result_file, vid):
                    raise ValueError(f"--result-file ({spec.result_file}) aliases input video {vid}")

    if _is_relative_to(spec.output_dir, spec.evaluator_root):
        rel_out_parts = spec.output_dir.relative_to(spec.evaluator_root).parts
        if any(_is_pruned_dir_name(part) for part in rel_out_parts):
            raise ValueError(
                f"--output-dir ({spec.output_dir}) inside evaluator_root must not use hidden/venv directory names"
            )
        if spec.output_dir.exists():
            for item in spec.output_dir.iterdir():
                if not _is_checkpoint_artifact_name(item.name):
                    raise ValueError(
                        f"--output-dir ({spec.output_dir}) inside evaluator_root contains "
                        f"non-checkpoint entry {item.name!r}; choose a dedicated output directory"
                    )

    if _is_relative_to(spec.result_file, spec.evaluator_root):
        rel_res_parts = spec.result_file.relative_to(spec.evaluator_root).parts
        if any(_is_pruned_dir_name(part) for part in rel_res_parts[:-1]):
            raise ValueError(
                f"--result-file ({spec.result_file}) inside evaluator_root must not use hidden/venv directories"
            )
        if spec.result_file.suffix.lower() != ".json":
            raise ValueError(
                f"--result-file ({spec.result_file}) inside evaluator_root must be a dedicated .json result file"
            )
        parent = spec.result_file.parent
        if parent != spec.evaluator_root and parent.exists():
            for sibling in parent.iterdir():
                if sibling.suffix in (".py", ".pyc", ".pyo", ".patch", ".sh"):
                    raise ValueError(
                        f"--result-file ({spec.result_file}) must not be placed in source directory {parent}"
                    )


def validate_identity_spec(spec: ScoringIdentitySpec) -> None:
    if not spec.evaluator_root.is_dir():
        raise FileNotFoundError(f"evaluator root is missing or not a directory: {spec.evaluator_root}")
    if not spec.config.is_file():
        raise FileNotFoundError(f"AMT config is missing: {spec.config}")
    if not spec.checkpoint.is_file():
        raise FileNotFoundError(f"AMT checkpoint is missing: {spec.checkpoint}")
    if not spec.videos_dir.is_dir():
        raise FileNotFoundError(f"organized videos directory is missing: {spec.videos_dir}")

    runner_dir = Path(__file__).resolve().parent
    runner_scorers_dir = runner_dir / "scorers"
    if spec.evaluator_root == runner_dir or _is_relative_to(runner_dir, spec.evaluator_root):
        raise ValueError(f"--evaluator-root ({spec.evaluator_root}) must not equal or contain {runner_dir}")
    if _is_relative_to(spec.evaluator_root, runner_dir) and not (
        not runner_scorers_dir.is_symlink()
        and spec.evaluator_root != runner_scorers_dir
        and _is_relative_to(spec.evaluator_root, runner_scorers_dir)
    ):
        raise ValueError(
            f"--evaluator-root ({spec.evaluator_root}) inside {runner_dir} must live under {runner_scorers_dir}"
        )

    pbench_dir = (spec.evaluator_root / "pbench").resolve()
    if _is_relative_to(spec.videos_dir, spec.evaluator_root):
        if spec.videos_dir == spec.evaluator_root or _overlaps_tree(spec.videos_dir, pbench_dir):
            raise ValueError(f"--videos-dir ({spec.videos_dir}) overlaps evaluator source under {spec.evaluator_root}")
        for child in spec.videos_dir.rglob("*.py"):
            raise ValueError(
                f"--videos-dir ({spec.videos_dir}) inside evaluator_root must not contain Python source ({child})"
            )

    validate_output_destinations(spec)


def _is_pruned_dir_name(name: str) -> bool:
    return name in _PRUNED_DIR_NAMES or name.startswith(".venv") or name.startswith("venv")


def _is_pruned_file_name(name: str, *, parent: Path | None = None) -> bool:
    if name in _PRUNED_FILE_NAMES:
        return True
    if name.endswith(_PRUNED_FILE_SUFFIXES):
        # Ignore sibling .pyc/.pyo only when the corresponding .py source exists;
        # hash sourceless bytecode files so they cannot change behavior invisibly.
        if parent is None:
            return True
        stem = name[: -len(".pyc")]
        return (parent / f"{stem}.py").exists()
    return name.startswith(".") and name.endswith(".tmp")


def _is_excluded_path(candidate: Path, rel_parts: tuple[str, ...], exclude_paths: tuple[Path, ...]) -> bool:
    for ex in exclude_paths:
        if candidate == ex or _is_relative_to(candidate, ex):
            return True
    if not rel_parts:
        return False
    for part in rel_parts[:-1]:
        if _is_pruned_dir_name(part):
            return True
    last = rel_parts[-1]
    return _is_pruned_dir_name(last) or _is_pruned_file_name(last, parent=candidate.parent)


def _hash_evaluator_tree(root: Path, *, exclude_paths: tuple[Path, ...]) -> tuple[str, int]:
    entries: list[tuple[str, str, str]] = []

    def walk_dir(current: Path, rel_prefix: tuple[str, ...], active_real_dirs: frozenset[Path]) -> None:
        for child in sorted(current.iterdir(), key=lambda p: p.name):
            rel_parts = (*rel_prefix, child.name)
            lexical_path = current / child.name
            if _is_excluded_path(lexical_path, rel_parts, exclude_paths):
                continue
            if child.is_symlink():
                if not child.exists():
                    raise ValueError(f"broken symlink inside evaluator_root: {lexical_path}")
                resolved_target = child.resolve()
                if _is_excluded_path(resolved_target, rel_parts, exclude_paths):
                    continue
                if resolved_target.is_dir():
                    if resolved_target in active_real_dirs:
                        raise ValueError(f"symlink directory loop inside evaluator_root: {lexical_path}")
                    walk_dir(child, rel_parts, active_real_dirs | {resolved_target})
                elif resolved_target.is_file():
                    entries.append(("/".join(rel_parts), "symlink_file", sha256_file(resolved_target)))
                else:
                    raise ValueError(f"unsupported symlink target inside evaluator_root: {lexical_path}")
            elif child.is_dir():
                resolved_dir = child.resolve()
                if _is_excluded_path(resolved_dir, rel_parts, exclude_paths):
                    continue
                walk_dir(child, rel_parts, active_real_dirs | {resolved_dir})
            elif child.is_file():
                resolved_file = child.resolve()
                if _is_excluded_path(resolved_file, rel_parts, exclude_paths):
                    continue
                entries.append(("/".join(rel_parts), "file", sha256_file(resolved_file)))

    walk_dir(root, (), frozenset({root.resolve()}))
    entries.sort()
    return canonical_json_sha256(entries), len(entries)


def _git_evaluator_state(root: Path, *, exclude_paths: tuple[Path, ...]) -> dict[str, Any] | None:
    repo_root: Path | None = None
    for candidate in (root, root.parent):
        if (candidate / ".git").exists():
            repo_root = candidate.resolve()
            break
    if repo_root is None:
        return None

    try:
        head_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if head_proc.returncode != 0:
            return None
        head = head_proc.stdout.strip()
        rel_eval = "." if root == repo_root else str(root.relative_to(repo_root))
        status_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain=v1", "-z", "-uall", "--", rel_eval],
            capture_output=True,
            check=False,
            timeout=10,
        )
        if status_proc.returncode != 0:
            return None
    except (FileNotFoundError, subprocess.SubprocessError):
        return None

    tokens = status_proc.stdout.split(b"\0")
    filtered_status: list[tuple[str, str, str | None]] = []
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if not entry:
            continue
        xy = entry[:2].decode("utf-8", errors="replace")
        raw_rel = os.fsdecode(entry[3:])
        paths_to_record = [raw_rel]
        if xy[0] in ("R", "C") and idx < len(tokens) and tokens[idx]:
            paths_to_record.append(os.fsdecode(tokens[idx]))
            idx += 1
        for repo_rel_str in paths_to_record:
            candidate = repo_root / repo_rel_str
            if not (candidate == root or _is_relative_to(candidate, root)):
                resolved_candidate = candidate.resolve() if candidate.exists() else candidate
                if not (resolved_candidate == root or _is_relative_to(resolved_candidate, root)):
                    continue
                rel_parts = resolved_candidate.relative_to(root).parts
                check_path = resolved_candidate
            else:
                rel_parts = candidate.relative_to(root).parts
                check_path = candidate.resolve() if (candidate.exists() and not candidate.is_symlink()) else candidate
            if _is_excluded_path(check_path, rel_parts, exclude_paths):
                continue
            content_digest: str | None = None
            if candidate.is_symlink():
                if not candidate.exists():
                    raise ValueError(f"broken symlink inside evaluator_root: {candidate}")
                target = candidate.resolve()
                if target.is_file():
                    content_digest = sha256_file(target)
            elif candidate.is_file():
                content_digest = sha256_file(candidate)
            filtered_status.append((xy, "/".join(rel_parts), content_digest))

    filtered_status.sort()
    return {
        "repo_root": str(repo_root),
        "head": head,
        "status_sha256": canonical_json_sha256(filtered_status),
        "dirty_count": len(filtered_status),
    }


def _hash_patches(patches_dir: Path | None) -> str:
    patch_entries: list[tuple[str, str]] = []
    if patches_dir is not None and patches_dir.is_dir():
        for patch_file in sorted(patches_dir.iterdir(), key=lambda p: p.name):
            if patch_file.suffix.lower() in (".patch", ".diff") and (patch_file.is_file() or patch_file.is_symlink()):
                resolved = patch_file.resolve()
                if not resolved.is_file():
                    raise FileNotFoundError(f"bundled patch target is missing: {patch_file}")
                patch_entries.append((f"bundled/{patch_file.name}", sha256_file(resolved)))

    for env_key in ("PAIBENCH_COMPAT_PATCH", "PAIBENCH_OBJECT_GATHER_PATCH"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            env_patch = Path(env_val).expanduser().resolve()
            if not env_patch.is_file():
                raise FileNotFoundError(f"{env_key} points to a missing patch file: {env_patch}")
            patch_entries.append((f"env:{env_key}:{env_patch.name}", sha256_file(env_patch)))

    return canonical_json_sha256(patch_entries)


def _hash_lock_files(root: Path) -> dict[str, str]:
    lock_digests: dict[str, str] = {}
    search_roots: list[tuple[str, Path]] = [("evaluator_root", root)]
    if root.name == "generation":
        search_roots.append(("repo_root", root.parent))
    for prefix, base in search_roots:
        for name in ("pyproject.toml", "uv.lock", "scorer_environment.freeze.txt"):
            candidate = base / name
            if candidate.is_symlink() and not candidate.exists():
                raise ValueError(f"broken lockfile symlink: {candidate}")
            if candidate.is_file():
                lock_digests[f"{prefix}/{name}"] = sha256_file(candidate.resolve())
    return lock_digests


def effective_search_paths(evaluator_root: Path) -> list[str]:
    require_isolated_startup()
    ordered: list[str] = []
    seen: set[str] = set()
    for raw_entry in (str(evaluator_root.resolve()), *sys.path):
        resolved = str((Path.cwd() if raw_entry == "" else Path(raw_entry)).resolve())
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(resolved)
    return ordered


def _installed_packages_sha256(search_paths: list[str]) -> str:
    """Hash installed distributions while preserving sys.path import precedence."""
    effective_winning: dict[str, tuple[str, str, int]] = {}
    precedence_records: list[tuple[int, str, str, str]] = []
    for path_index, path_entry in enumerate(search_paths):
        per_entry_records: set[tuple[str, str, str]] = set()
        for dist in importlib_metadata.distributions(path=[path_entry]):
            raw_name = dist.metadata.get("Name") or ""
            norm_name = _CANONICAL_NAME_RE.sub("-", raw_name).strip("-").lower()
            version = dist.version or ""
            direct_url = (dist.read_text("direct_url.json") or "").strip()
            if not norm_name:
                continue
            per_entry_records.add((norm_name, version, direct_url))
            if norm_name not in effective_winning:
                effective_winning[norm_name] = (version, direct_url, path_index)
        for norm_name, version, direct_url in sorted(per_entry_records):
            precedence_records.append((path_index, norm_name, version, direct_url))
    return canonical_json_sha256(
        {
            "effective": sorted((name, *meta) for name, meta in effective_winning.items()),
            "by_search_path": precedence_records,
        }
    )


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "resolved_path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def content_file_identity(path: Path) -> dict[str, Any]:
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f"broken symlink for required file: {path}")
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"required file is missing: {path}")
    stat = resolved.stat()
    return {
        "path": str(path),
        "resolved_path": str(resolved),
        "size": stat.st_size,
        "sha256": sha256_file(resolved),
    }


def build_scoring_identity(spec: ScoringIdentitySpec) -> dict[str, Any]:
    require_isolated_startup()
    validate_identity_spec(spec)
    search_paths = effective_search_paths(spec.evaluator_root)
    source_tree_sha256, source_file_count = _hash_evaluator_tree(
        spec.evaluator_root,
        exclude_paths=spec.exclude_paths,
    )
    identity_body: dict[str, Any] = {
        "runner_version": RUNNER_VERSION,
        "evaluator_root": str(spec.evaluator_root),
        "videos_dir": str(spec.videos_dir),
        "config": content_file_identity(spec.config),
        "checkpoint": content_file_identity(spec.checkpoint),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "source_tree_sha256": source_tree_sha256,
        "source_file_count": source_file_count,
        "patches_sha256": _hash_patches(spec.patches_dir),
        "lock_files": _hash_lock_files(spec.evaluator_root),
        "git": _git_evaluator_state(spec.evaluator_root, exclude_paths=spec.exclude_paths),
        "python_environment": {
            "executable": str(Path(sys.executable).resolve()),
            "version": sys.version,
            "search_paths": search_paths,
            "packages_sha256": _installed_packages_sha256(search_paths),
        },
    }
    digest = canonical_json_sha256(identity_body)
    return {**identity_body, "digest": digest}


def read_records(
    path: Path,
    *,
    expected_digest: str | None = None,
    require_digest: bool = False,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = strict_json_loads(path.read_text(encoding="utf-8"), source=path)
    if not isinstance(records, list):
        raise TypeError(f"expected a JSON list in {path}")
    validated: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"expected a JSON object at {path}[{idx}]")
        video_path = record.get("video_path")
        if not isinstance(video_path, str) or not video_path:
            raise ValueError(f"invalid video_path at {path}[{idx}]")
        if "video_results" not in record:
            raise ValueError(f"missing video_results at {path}[{idx}] ({video_path})")
        score = parse_finite_score(record["video_results"], context=f"{path}:{video_path}")
        record_digest = record.get("evaluator_digest")
        if record_digest is not None and (not isinstance(record_digest, str) or not record_digest):
            raise ValueError(f"invalid evaluator_digest at {path}[{idx}] ({video_path})")
        if (require_digest or expected_digest is not None) and record_digest is None:
            raise RuntimeError(
                f"worker checkpoint {path} contains legacy unstamped record for {video_path}; "
                f"remove stale files in {path.parent} or choose a new --output-dir"
            )
        if expected_digest is not None and record_digest != expected_digest:
            raise RuntimeError(
                f"evaluator digest mismatch in {path} for {video_path}: "
                f"checkpoint={record_digest} != current={expected_digest}"
            )
        normalized: dict[str, Any] = {"video_path": video_path, "video_results": score}
        if record_digest is not None:
            normalized["evaluator_digest"] = record_digest
        validated.append(normalized)
    return validated


def write_json_atomic(path: Path, value: object) -> None:
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def discover_videos(videos_dir: Path) -> list[Path]:
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"organized videos directory is missing: {videos_dir}")
    videos = sorted(
        (path.absolute() for path in videos_dir.iterdir() if path.suffix.lower() == ".mp4" and path.is_file()),
        key=lambda path: path.name,
    )
    if not videos:
        raise ValueError(f"no MP4 videos found in {videos_dir}")
    names = [path.name for path in videos]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate video names found in {videos_dir}")
    return videos


def build_manifest(
    *,
    task: str,
    model_name: str,
    videos: list[Path],
    identity_spec: ScoringIdentitySpec,
) -> dict[str, Any]:
    require_isolated_startup()
    scoring_identity = build_scoring_identity(identity_spec)
    return {
        "runner_version": RUNNER_VERSION,
        "task": task,
        "model_name": model_name,
        "evaluator_root": str(identity_spec.evaluator_root),
        "config": scoring_identity["config"],
        "checkpoint": scoring_identity["checkpoint"],
        "identity_spec": identity_spec.to_dict(),
        "scoring_identity": scoring_identity,
        "videos": [file_identity(path) for path in videos],
    }


def _load_verified_manifest(manifest_path: Path) -> tuple[dict[str, Any], ScoringIdentitySpec, str]:
    if not manifest_path.is_file():
        raise RuntimeError(f"missing manifest file: {manifest_path}")
    manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"), source=manifest_path)
    if not isinstance(manifest, dict):
        raise RuntimeError(f"manifest in {manifest_path} must be a JSON object")
    if manifest.get("runner_version") != RUNNER_VERSION:
        raise RuntimeError(
            f"unsupported manifest runner_version={manifest.get('runner_version')!r} in {manifest_path} "
            f"(expected {RUNNER_VERSION}); remove stale shards in {manifest_path.parent} and any stale result file, "
            "or choose a new --output-dir and --result-file"
        )
    scoring_identity = manifest.get("scoring_identity")
    if not isinstance(scoring_identity, dict) or not isinstance(scoring_identity.get("digest"), str):
        raise RuntimeError(f"manifest in {manifest_path} is missing scoring_identity.digest")
    spec = ScoringIdentitySpec.from_dict(manifest.get("identity_spec"))
    return manifest, spec, scoring_identity["digest"]


def _ensure_overwrite_safe_result_file(result_file: Path) -> None:
    """When result_file already exists on resume/merge, ensure it is a prior motion_smoothness output."""
    if not result_file.exists():
        return
    if result_file.is_dir():
        raise RuntimeError(f"result_file points to a directory: {result_file}")
    try:
        raw_text = result_file.read_text(encoding="utf-8")
        existing = strict_json_loads(raw_text, source=result_file)
    except Exception as exc:
        raise RuntimeError(f"refusing to overwrite existing non-result file at {result_file}: {exc}") from exc
    if (
        not isinstance(existing, dict)
        or set(existing.keys()) != {"motion_smoothness"}
        or not isinstance(existing["motion_smoothness"], list)
        or len(existing["motion_smoothness"]) != 2
    ):
        raise RuntimeError(
            f"refusing to overwrite existing file at {result_file} because it is not a motion_smoothness result JSON"
        )
    parse_finite_score(existing["motion_smoothness"][0], context=f"{result_file}:motion_smoothness[0]")


def prepare_manifest(output_dir: Path, result_file: Path, manifest: dict[str, Any]) -> None:
    manifest_path = output_dir / "manifest.json"
    worker_files = sorted(output_dir.glob("worker_*.json"))
    if manifest_path.exists():
        previous = strict_json_loads(manifest_path.read_text(encoding="utf-8"), source=manifest_path)
        if previous != manifest:
            raise RuntimeError(
                f"manifest mismatch in {output_dir} (result file: {result_file}); "
                "evaluator code/environment, config/checkpoint, or input videos changed — "
                "remove stale files in --output-dir and --result-file to start a clean run, "
                "or choose a new --output-dir and --result-file"
            )
        _ensure_overwrite_safe_result_file(result_file)
        return
    if worker_files:
        raise RuntimeError(f"worker checkpoints exist without a manifest in {output_dir}")
    if result_file.exists():
        raise RuntimeError(f"result file exists without a matching manifest: {result_file}")
    write_json_atomic(manifest_path, manifest)


def collect_saved_records(
    output_dir: Path,
    *,
    expected_digest: str | None = None,
) -> dict[str, dict[str, Any]]:
    resolved_output_dir = output_dir.resolve()
    active_digest = expected_digest
    if active_digest is None:
        _, _, active_digest = _load_verified_manifest(resolved_output_dir / "manifest.json")

    by_video: dict[str, dict[str, Any]] = {}
    for path in sorted(resolved_output_dir.glob("worker_*.json")):
        for record in read_records(path, expected_digest=active_digest, require_digest=True):
            video_path = str(Path(record["video_path"]).absolute())
            normalized = {
                "video_path": video_path,
                "video_results": record["video_results"],
            }
            if video_path in by_video:
                raise ValueError(f"duplicate saved score for {video_path}")
            by_video[video_path] = normalized
    return by_video


def worker_main(
    worker_id: int,
    physical_gpu: str,
    spec_dict: dict[str, str | None],
    expected_digest: str,
    task_queue: mp.Queue,
    status_queue: mp.Queue,
) -> None:
    try:
        require_isolated_startup()
        os.environ["CUDA_VISIBLE_DEVICES"] = physical_gpu
        spec = ScoringIdentitySpec.from_dict(spec_dict)
        evaluator_root_str = str(spec.evaluator_root)
        if not sys.path or str(Path(sys.path[0]).resolve()) != evaluator_root_str:
            sys.path.insert(0, evaluator_root_str)

        _, manifest_spec, manifest_digest = _load_verified_manifest(spec.output_dir / "manifest.json")
        if manifest_spec != spec or manifest_digest != expected_digest:
            raise RuntimeError("worker identity_spec or expected_digest disagrees with manifest.json")
        live_digest = build_scoring_identity(spec)["digest"]
        if live_digest != expected_digest:
            raise RuntimeError(
                f"evaluator changed before worker {worker_id} started: live={live_digest} != expected={expected_digest}"
            )

        output_path = spec.output_dir / f"worker_{worker_id:02d}.json"
        records = read_records(output_path, expected_digest=live_digest, require_digest=True)

        # Redirect bytecode lookups and writes into a fresh per-worker temporary cache
        # so pre-existing __pycache__/*.pyc files (matching an older source with the same
        # size and mtime) can never be loaded in place of the fingerprinted .py source.
        with tempfile.TemporaryDirectory(prefix="paibench_pyc_") as pycache_dir:
            previous_pycache_prefix = sys.pycache_prefix
            sys.pycache_prefix = pycache_dir
            importlib.invalidate_caches()
            try:
                from pbench.motion_smoothness import MotionSmoothness

                motion = MotionSmoothness(str(spec.config), str(spec.checkpoint), "cuda")
                status_queue.put(("ready", worker_id, physical_gpu, ""))

                while True:
                    try:
                        video_path = task_queue.get(timeout=5)
                    except queue.Empty:
                        continue
                    if video_path is None:
                        break
                    try:
                        score = parse_finite_score(motion.motion_score(video_path), context=str(video_path))
                        records.append(
                            {
                                "video_path": video_path,
                                "video_results": score,
                                "evaluator_digest": live_digest,
                            }
                        )
                        write_json_atomic(output_path, records)
                        status_queue.put(("done", worker_id, video_path, score))
                    except Exception:
                        status_queue.put(("error", worker_id, video_path, traceback.format_exc()))
                status_queue.put(("exit", worker_id, physical_gpu, ""))
            finally:
                sys.pycache_prefix = previous_pycache_prefix
    except Exception:
        status_queue.put(("fatal", worker_id, physical_gpu, traceback.format_exc()))
        raise


def write_merged_result(
    *,
    output_dir: Path,
    result_file: Path,
    videos: list[str],
    identity_spec: ScoringIdentitySpec | None = None,
    verify_live: bool = True,
) -> float:
    if verify_live:
        require_isolated_startup()
    resolved_output_dir = _resolve_checked_path(output_dir, "--output-dir")
    resolved_result_file = _resolve_checked_path(result_file, "--result-file")
    _, manifest_spec, manifest_digest = _load_verified_manifest(resolved_output_dir / "manifest.json")
    if resolved_output_dir != manifest_spec.output_dir:
        raise RuntimeError(f"output_dir mismatch against manifest: {resolved_output_dir} != {manifest_spec.output_dir}")
    if resolved_result_file != manifest_spec.result_file:
        raise RuntimeError(
            f"result_file mismatch against manifest: {resolved_result_file} != {manifest_spec.result_file}"
        )
    if identity_spec is not None and identity_spec != manifest_spec:
        raise RuntimeError("supplied identity_spec disagrees with manifest.json")
    validate_output_destinations(manifest_spec, allow_unavailable_inputs=not verify_live)
    _ensure_overwrite_safe_result_file(manifest_spec.result_file)

    if verify_live:
        live_digest = build_scoring_identity(manifest_spec)["digest"]
        if live_digest != manifest_digest:
            raise RuntimeError(
                f"live evaluator/checkpoint identity ({live_digest}) no longer matches "
                f"saved manifest ({manifest_digest}) in {manifest_spec.output_dir}"
            )

    saved = collect_saved_records(manifest_spec.output_dir, expected_digest=manifest_digest)
    target = set(videos)
    unexpected = set(saved) - target
    if unexpected:
        raise RuntimeError(f"found {len(unexpected)} results outside the input manifest")
    missing = [video_path for video_path in videos if video_path not in saved]
    if missing:
        raise RuntimeError(f"missing {len(missing)} motion-smoothness results")
    ordered = [saved[video_path] for video_path in videos]
    mean_score = parse_finite_score(
        fmean(record["video_results"] for record in ordered),
        context="merged motion_smoothness mean",
    )
    write_json_atomic(manifest_spec.result_file, {"motion_smoothness": [mean_score, ordered]})
    return mean_score


def main() -> None:
    require_isolated_startup()
    args = parse_args()
    if not args.model_name or Path(args.model_name).name != args.model_name:
        raise ValueError("--model-name must be one path component")
    if args.expected_count <= 0:
        raise ValueError("--expected-count must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must select at least one GPU")
    if len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("--gpus contains duplicate GPU identifiers")

    identity_spec = ScoringIdentitySpec.from_paths(
        evaluator_root=args.evaluator_root,
        config=args.config,
        checkpoint=args.checkpoint,
        videos_dir=args.videos_dir,
        output_dir=args.output_dir,
        result_file=args.result_file,
    )
    validate_identity_spec(identity_spec)
    videos_dir = identity_spec.videos_dir
    output_dir = identity_spec.output_dir
    result_file = identity_spec.result_file

    video_paths = discover_videos(videos_dir)
    if args.limit is not None:
        video_paths = video_paths[: args.limit]
    if len(video_paths) != args.expected_count:
        raise ValueError(f"expected {args.expected_count} videos, found {len(video_paths)} after applying --limit")
    videos = [str(path) for path in video_paths]

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(
        task=args.task,
        model_name=args.model_name,
        videos=video_paths,
        identity_spec=identity_spec,
    )
    prepare_manifest(output_dir, result_file, manifest)
    expected_digest = manifest["scoring_identity"]["digest"]

    saved = collect_saved_records(output_dir, expected_digest=expected_digest)
    target = set(videos)
    unexpected = set(saved) - target
    if unexpected:
        raise ValueError(f"output directory contains {len(unexpected)} unexpected videos")
    pending = [video_path for video_path in videos if video_path not in saved]

    print(
        f"motion_smoothness task={args.task} model={args.model_name} "
        f"target={len(videos)} saved={len(saved)} pending={len(pending)} "
        f"workers={len(gpu_ids)}",
        flush=True,
    )

    if pending:
        context = mp.get_context("spawn")
        task_queue = context.Queue()
        status_queue = context.Queue()
        workers: list[mp.Process] = []
        spec_dict = identity_spec.to_dict()
        try:
            for worker_id, gpu_id in enumerate(gpu_ids):
                process = context.Process(
                    target=worker_main,
                    args=(
                        worker_id,
                        gpu_id,
                        spec_dict,
                        expected_digest,
                        task_queue,
                        status_queue,
                    ),
                )
                process.start()
                workers.append(process)

            # Start consumers before filling the queue so large evaluations
            # cannot fill the queue pipe before workers begin consuming tasks.
            for video_path in pending:
                task_queue.put(video_path)
            for _ in gpu_ids:
                task_queue.put(None)

            completed = len(saved)
            finished_workers: set[int] = set()
            failures: list[tuple[Any, ...]] = []
            while len(finished_workers) < len(workers):
                try:
                    message = status_queue.get(timeout=15)
                except queue.Empty:
                    for worker_id, process in enumerate(workers):
                        if worker_id not in finished_workers and not process.is_alive():
                            finished_workers.add(worker_id)
                            failures.append(("fatal", worker_id, process.exitcode, "worker exited without status"))
                    continue

                kind, worker_id, subject, detail = message
                if kind == "ready":
                    print(f"worker={worker_id} gpu={subject} ready", flush=True)
                elif kind == "done":
                    completed += 1
                    finite_detail = parse_finite_score(detail, context=str(subject))
                    print(
                        f"completed={completed}/{len(videos)} worker={worker_id} "
                        f"score={finite_detail:.10f} video={subject}",
                        flush=True,
                    )
                elif kind in {"error", "fatal"}:
                    failures.append(message)
                    print(f"{kind} worker={worker_id} subject={subject}\n{detail}", flush=True)
                    if kind == "fatal":
                        finished_workers.add(worker_id)
                elif kind == "exit":
                    finished_workers.add(worker_id)

            for process in workers:
                process.join()
            bad_exit_codes = [process.exitcode for process in workers if process.exitcode != 0]
            if bad_exit_codes or failures:
                raise RuntimeError(f"worker failures={len(failures)} exit_codes={bad_exit_codes}")
        except BaseException:
            for process in workers:
                if process.is_alive():
                    process.terminate()
            for process in workers:
                process.join()
            raise
        finally:
            task_queue.cancel_join_thread()
            status_queue.cancel_join_thread()
            task_queue.close()
            status_queue.close()

    mean_score = write_merged_result(
        output_dir=output_dir,
        result_file=result_file,
        videos=videos,
        identity_spec=identity_spec,
    )
    print(f"motion_smoothness {mean_score:.12f}", flush=True)
    print(f"saved {result_file}", flush=True)


if __name__ == "__main__":
    main()
