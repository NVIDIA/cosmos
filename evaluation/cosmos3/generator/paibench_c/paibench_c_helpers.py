# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared configuration, validation, inference-orchestration, and evaluation helpers for PAI-Bench-C."""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

NUM_FRAMES = 121
MIN_VALID_VIDEO_BYTES = 50_000
MIN_EVAL_WEIGHT_BYTES = 1_000_000
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
VISION_PATH_MODALITIES = frozenset({"edge", "blur"})
ALL_MODALITIES = ("edge", "blur", "depth", "seg")
MODALITY_CONTROL_KEY = {
    "edge": "canny_path",
    "blur": "blur_path",
    "depth": "depth_path",
    "seg": "seg_path",
}
EVAL_ZIP_WEIGHT_RELPATHS = (
    "checkpoint/sam2/sam2_hiera_large.pt",
    "checkpoint/DOVER/DOVER.pth",
    "checkpoint/video_depth_anything/video_depth_anything_vits.pth",
)
MAX_CP_SIZE = 32

_SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
    "C128": 16,
}

_SANITIZED_PYTHON_ENV_KEYS = (
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "MPLBACKEND",
    "UV_PROJECT_ENVIRONMENT",
)

_PAIBENCH_C_CANDIDATE_RELPATHS = (
    ".agents/skills/evaluation/cosmos3/generator/paibench_c",
    ".claude/skills/evaluation/cosmos3/generator/paibench_c",
    "skills/evaluation/cosmos3/generator/paibench_c",
    "evaluation/cosmos3/generator/paibench_c",
)
_PAIBENCH_C_LAYOUT_SUFFIXES = tuple(Path(rel).parts for rel in _PAIBENCH_C_CANDIDATE_RELPATHS)

REGISTERED_CHECKPOINT_NAMES = frozenset(
    {
        "Cosmos3-Nano",
        "Cosmos3-Edge",
        "Cosmos3-Super",
        "Cosmos3-Super-Image2Video",
        "Cosmos3-Super-Text2Image",
        "Cosmos3-Super-Text2Image-4Step",
        "Cosmos3-Super-Image2Video-4Step",
    }
)
REGISTERED_HF_REPO_TO_NAME = {f"nvidia/{name}": name for name in REGISTERED_CHECKPOINT_NAMES}

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?/[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_GPU_UUID_RE = re.compile(r"^GPU-[A-Za-z0-9-]+$")
_MIG_UUID_RE = re.compile(r"^MIG-[A-Za-z0-9/-]+$")

# Active session configuration populated by configure_environment().
_ACTIVE_CONFIG: dict[str, Any] = {}


def _env_nonempty(key: str) -> str | None:
    val = os.environ.get(key, "")
    return val if val != "" else None


def _clean_subprocess_env(overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    """Return subprocess env stripped of Jupyter/Python/venv overrides while preserving LD_LIBRARY_PATH."""
    env = {k: v for k, v in os.environ.items() if k not in _SANITIZED_PYTHON_ENV_KEYS}
    if overrides:
        for k, v in overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return env


def _realpath_strict(path: Path | str, label: str = "path") -> Path:
    try:
        return Path(os.path.realpath(path, strict=True))
    except OSError as exc:
        raise RuntimeError(f"Cannot resolve {label} {path!r}: {exc}") from exc


def _resolve_parent_preserving_leaf(raw: str | Path, initial_cwd: Path, label: str = "path") -> Path:
    s = os.path.expanduser(str(raw))
    if s != "/":
        s = s.rstrip("/")
    if not s:
        return _realpath_strict(initial_cwd, label)
    if s == "/":
        return Path("/")
    full = s if s.startswith("/") else f"{initial_cwd}/{s}"
    parent_str, _, leaf = full.rpartition("/")
    parent_str = parent_str or "/"
    if leaf in {"", ".", ".."}:
        return _realpath_strict(full, label)
    cur = parent_str
    missing_parts: list[str] = []
    while True:
        if os.path.exists(cur):
            phys_base = _realpath_strict(cur, f"{label} parent")
            break
        if os.path.lexists(cur):
            _realpath_strict(cur, f"{label} parent")
        head, _, tail = cur.rpartition("/")
        missing_parts.append(tail)
        cur = head or "/"
    for part in reversed(missing_parts):
        phys_base = phys_base / part
    return phys_base / leaf


def _canonical_protected_path(
    path: Path | str,
    initial_cwd: Path | None = None,
    label: str = "protected path",
) -> Path:
    base_cwd = initial_cwd if initial_cwd is not None else Path(os.environ.get("_PAIBENCH_C_INITIAL_CWD", os.getcwd()))
    probe = _resolve_parent_preserving_leaf(path, base_cwd, label)
    if probe.exists():
        return _realpath_strict(probe, label)
    return probe


def failure_marker_path(cache_root: Path, kind: str, owner_path: Path) -> Path:
    owner_key = str(_canonical_protected_path(owner_path, label=f"{kind} owner"))
    digest = hashlib.sha256(owner_key.encode("utf-8")).hexdigest()[:12]
    return Path(cache_root) / f"{kind}_{digest}"


def is_framework_checkout(path: Path) -> bool:
    try:
        return (path / "pyproject.toml").is_file() and (path / "cosmos_framework").is_dir()
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect checkout candidate {path}: {exc}") from exc


def is_paibench_c_dir(path: Path) -> bool:
    try:
        return (path / "assets" / "tasks.json").is_file() and (path / "specs" / "edge.json").is_file()
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect PAIBENCH_C_ROOT candidate {path}: {exc}") from exc


def _is_checkout_boundary(path: Path) -> bool:
    if is_framework_checkout(path):
        return True
    if (path / ".git").exists() or (path / "COOKBOOK.md").is_file():
        return True
    for nested in (path / "packages" / "cosmos3", path / "packages" / "cosmos-framework"):
        if nested.exists() and is_framework_checkout(nested):
            return True
    return False


def _owning_root_for_recipe(recipe_dir: Path) -> Path | None:
    phys = _realpath_strict(recipe_dir, "paibench_c directory")
    parts = phys.parts
    matched_owners: list[Path] = []
    # Collect matching layout roots from innermost (shortest suffix) to outermost (longest suffix).
    for suffix in sorted(_PAIBENCH_C_LAYOUT_SUFFIXES, key=len):
        n = len(suffix)
        if len(parts) > n and parts[-n:] == suffix:
            matched_owners.append(phys.parents[n - 1])
    if not matched_owners:
        return None
    # Stop at the innermost matching root that is itself a real checkout boundary
    # (e.g. a standalone Cosmos repo named `skills/` inside an outer Framework checkout).
    for owner in matched_owners:
        if _is_checkout_boundary(owner):
            return owner
    return matched_owners[-1]


def _dir_contains_path(base: Path, target: Path) -> bool:
    if not base.is_dir():
        return False
    try:
        base_phys = Path(os.path.realpath(base, strict=True))
    except OSError:
        return False
    return target == base_phys or target.is_relative_to(base_phys)


def find_repo_root(start: Path) -> Path | None:
    phys = _realpath_strict(start, "repo search start")
    agent_skills_eval_root: Path | None = None
    skills_eval_root: Path | None = None
    eval_root: Path | None = None
    legacy_root: Path | None = None
    cosmos_doc_root: Path | None = None
    for candidate in (phys, *phys.parents):
        if is_framework_checkout(candidate):
            return candidate
        for rel in _PAIBENCH_C_CANDIDATE_RELPATHS:
            cand = candidate / rel
            if cand.exists() and is_paibench_c_dir(cand) and _owning_root_for_recipe(cand) == candidate:
                return candidate
        if agent_skills_eval_root is None and (
            _dir_contains_path(candidate / ".agents" / "skills" / "evaluation" / "cosmos3", phys)
            or _dir_contains_path(candidate / ".claude" / "skills" / "evaluation" / "cosmos3", phys)
        ):
            agent_skills_eval_root = candidate
        if skills_eval_root is None and _dir_contains_path(candidate / "skills" / "evaluation" / "cosmos3", phys):
            skills_eval_root = candidate
        if eval_root is None and _dir_contains_path(candidate / "evaluation" / "cosmos3", phys):
            eval_root = candidate
        if legacy_root is None and (candidate / "cookbooks" / "cosmos3").is_dir():
            legacy_root = candidate
        if cosmos_doc_root is None and (candidate / "COOKBOOK.md").is_file():
            cosmos_doc_root = candidate
    return agent_skills_eval_root or skills_eval_root or eval_root or legacy_root or cosmos_doc_root


def resolve_paibench_c_root(start: Path, initial_cwd: Path) -> Path:
    override = _env_nonempty("PAIBENCH_C_ROOT")
    if override is not None:
        raw_p = Path(os.path.expanduser(override))
        anchored = raw_p if raw_p.is_absolute() else (initial_cwd / raw_p)
        resolved = _realpath_strict(anchored, "PAIBENCH_C_ROOT")
        if not is_paibench_c_dir(resolved):
            raise FileNotFoundError(f"PAIBENCH_C_ROOT={resolved} is missing assets/tasks.json or specs/edge.json.")
        return resolved

    phys_start = _realpath_strict(start, "notebook search start")
    for candidate in (phys_start, *phys_start.parents):
        if is_paibench_c_dir(candidate):
            return _realpath_strict(candidate, "paibench_c directory")

    for candidate in (phys_start, *phys_start.parents):
        for rel in _PAIBENCH_C_CANDIDATE_RELPATHS:
            cand = candidate / rel
            if cand.exists() and is_paibench_c_dir(cand):
                return _realpath_strict(cand, "paibench_c directory")

    raise FileNotFoundError(
        f"Cannot locate paibench_c directory (assets/tasks.json) from {phys_start}. "
        "Launch Jupyter inside a Cosmos or Cosmos Framework checkout or set PAIBENCH_C_ROOT explicitly."
    )


def default_framework_repo(cosmos_root: Path) -> Path:
    for cand in (cosmos_root, cosmos_root / "packages" / "cosmos3", cosmos_root / "packages" / "cosmos-framework"):
        if cand.exists() and is_framework_checkout(cand):
            return _realpath_strict(cand, "COSMOS3_REPO")
    return cosmos_root / "packages" / "cosmos-framework"


def prepare_framework_repo_path(raw: str | Path, initial_cwd: Path) -> Path:
    probe = _resolve_parent_preserving_leaf(raw, initial_cwd, "COSMOS3_REPO")
    if probe.is_symlink() and not probe.exists():
        return probe
    if probe.exists():
        if is_framework_checkout(probe):
            return _realpath_strict(probe, "COSMOS3_REPO")
        return probe
    return probe


def ensure_framework_checkout(repo_path: Path, git_url: str) -> Path:
    if repo_path.is_symlink() and not repo_path.exists():
        try:
            os.path.realpath(repo_path, strict=True)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"COSMOS3_REPO={repo_path} is a symlink loop: {exc}") from exc
        raise RuntimeError(f"COSMOS3_REPO={repo_path} is a dangling symlink.")
    if repo_path.exists():
        if not repo_path.is_dir():
            raise RuntimeError(f"COSMOS3_REPO={repo_path} exists and is not a directory.")
        if is_framework_checkout(repo_path):
            return _realpath_strict(repo_path, "COSMOS3_REPO")
        raise RuntimeError(
            f"COSMOS3_REPO={repo_path} exists without pyproject.toml + cosmos_framework/ "
            "(non-framework directory or incomplete clone). Remove it or point COSMOS3_REPO at a valid checkout."
        )
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    env = _clean_subprocess_env({"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"})
    subprocess.run(
        ["git", "-c", "credential.helper=", "clone", "--", git_url, str(repo_path)],
        check=True,
        env=env,
    )
    if not is_framework_checkout(repo_path):
        raise RuntimeError(f"Cloned {git_url} into {repo_path}, but cosmos_framework/ was not found.")
    return _realpath_strict(repo_path, "COSMOS3_REPO")


def _sanitize_slug_stem(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return cleaned or "ckpt"


def _is_explicit_local_path(raw: str) -> bool:
    return raw in {".", "..", "~"} or raw.startswith(("/", "./", "../", "~/"))


def _is_hf_repo_id(raw: str) -> bool:
    return ".." not in raw and bool(_HF_REPO_ID_RE.fullmatch(raw))


def resolve_checkpoint(raw_ckpt: str | None, initial_cwd: Path, output_root: Path) -> tuple[str, str]:
    """Resolve PAIBENCH_C_CHECKPOINT into (checkpoint_spec, collision_safe_output_slug).

    Supports:
    - Registered Cosmos3 friendly names (e.g. ``Cosmos3-Nano``, ``Cosmos3-Super``)
    - Official HuggingFace repo IDs (e.g. ``nvidia/Cosmos3-Nano`` or ``hf://nvidia/Cosmos3-Nano``) -> mapped to registered names
    - Custom HuggingFace repo IDs (``org/repo`` or ``hf://org/repo``) -> materialized to local snapshot at inference time
    - Object-store URIs (``s3://...``)
    - Local checkpoint directories (explicit ``./``, ``../``, ``/``, ``~/`` or existing relative paths)
    """
    ckpt = (raw_ckpt or "").strip() or "Cosmos3-Nano"
    if ckpt in REGISTERED_CHECKPOINT_NAMES:
        slug = ckpt
        resolved_ckpt = ckpt
    elif ckpt.startswith("s3://"):
        norm = ckpt.rstrip("/")
        stem = _sanitize_slug_stem(norm.rsplit("/", 1)[-1]) or "s3"
        digest = hashlib.sha256(norm.encode()).hexdigest()[:8]
        slug = f"s3-{stem}-{digest}"
        resolved_ckpt = norm
    elif ckpt.startswith("hf://"):
        hf_body = ckpt.removeprefix("hf://").rstrip("/")
        if not _is_hf_repo_id(hf_body):
            raise ValueError(f"Invalid HuggingFace checkpoint URI {ckpt!r}; expected hf://org/repo.")
        if hf_body in REGISTERED_HF_REPO_TO_NAME:
            resolved_ckpt = REGISTERED_HF_REPO_TO_NAME[hf_body]
            slug = resolved_ckpt
        else:
            stem = _sanitize_slug_stem(hf_body.replace("/", "-")) or "hf"
            digest = hashlib.sha256(hf_body.encode()).hexdigest()[:8]
            slug = f"hf-{stem}-{digest}"
            resolved_ckpt = f"hf://{hf_body}"
    else:
        expanded = Path(os.path.expanduser(ckpt))
        anchored = expanded if expanded.is_absolute() else (initial_cwd / expanded)
        explicit_local = _is_explicit_local_path(ckpt)
        if explicit_local or anchored.exists() or anchored.is_symlink():
            phys = _realpath_strict(anchored, "PAIBENCH_C_CHECKPOINT")
            if not phys.is_dir():
                raise FileNotFoundError(f"PAIBENCH_C_CHECKPOINT={ckpt!r} resolved to {phys}, which is not a directory.")
            stem = _sanitize_slug_stem(phys.name) or "checkpoint"
            digest = hashlib.sha256(str(phys).encode()).hexdigest()[:8]
            slug = f"{stem}-{digest}"
            resolved_ckpt = str(phys)
        elif _is_hf_repo_id(ckpt):
            if ckpt in REGISTERED_HF_REPO_TO_NAME:
                resolved_ckpt = REGISTERED_HF_REPO_TO_NAME[ckpt]
                slug = resolved_ckpt
            else:
                stem = _sanitize_slug_stem(ckpt.replace("/", "-")) or "hf"
                digest = hashlib.sha256(ckpt.encode()).hexdigest()[:8]
                slug = f"hf-{stem}-{digest}"
                resolved_ckpt = f"hf://{ckpt}"
        else:
            raise FileNotFoundError(
                f"PAIBENCH_C_CHECKPOINT={ckpt!r} is neither a registered checkpoint name, a HuggingFace "
                f"repo ID (org/repo or hf://org/repo), an s3:// URI, nor an existing local directory ({anchored})."
            )

    if slug in {"", ".", ".."} or "/" in slug or "\\" in slug:
        raise ValueError(f"Unsafe checkpoint output slug {slug!r} derived from {ckpt!r}.")
    target = output_root / slug
    if target.is_symlink():
        raise RuntimeError(f"Checkpoint output directory {target} must not be a symlink.")
    if target.exists():
        phys_out = _realpath_strict(output_root, "PAIBENCH_C_OUTPUT_ROOT")
        phys_target = _realpath_strict(target, "checkpoint output directory")
        if phys_target.parent != phys_out:
            raise RuntimeError(f"Checkpoint output path {phys_target} escapes output root {phys_out}.")
    return resolved_ckpt, slug


def materialize_inference_checkpoint(
    checkpoint: str,
    *,
    cosmos3_venv: Path | None = None,
    revision_pin_file: Path | None = None,
    has_existing_outputs: bool = False,
) -> str:
    """Return a --checkpoint-path argument accepted natively by cosmos_framework.scripts.inference.

    - Registered names, ``s3://`` URIs, and existing local directories are forwarded as-is.
    - Official ``nvidia/<RegisteredName>`` repo IDs map to their registered alias.
    - Custom HuggingFace ``org/repo`` (and explicit ``hf://org/repo``) IDs are downloaded into
      the local HF cache via ``huggingface_hub.snapshot_download`` (using
      ``cosmos3_venv/bin/python`` with ``HF_HOME`` and ``HF_TOKEN`` preserved) so native
      ``CheckpointOverrides`` receives a real local HF snapshot directory.
    - Explicit ``hf://`` URIs NEVER fall back to a same-named local directory.
    - When ``revision_pin_file`` is supplied, the resolved snapshot revision is persisted on
      first download and pinned on subsequent resumes so chunks never mix revisions.
    """
    ckpt = checkpoint.strip()
    if ckpt in REGISTERED_CHECKPOINT_NAMES or ckpt.startswith("s3://"):
        return ckpt
    force_remote = ckpt.startswith("hf://")
    if force_remote:
        ckpt = ckpt.removeprefix("hf://").rstrip("/")
    if ckpt in REGISTERED_HF_REPO_TO_NAME:
        return REGISTERED_HF_REPO_TO_NAME[ckpt]
    if not force_remote:
        local_probe = Path(os.path.expanduser(ckpt))
        if local_probe.is_dir():
            return str(_realpath_strict(local_probe, "PAIBENCH_C_CHECKPOINT"))
    if not _is_hf_repo_id(ckpt):
        raise ValueError(
            f"Unsupported inference checkpoint {checkpoint!r}: expected a registered Cosmos3 name, "
            "an existing local directory, an s3:// URI, or a HuggingFace org/repo ID."
        )

    pinned_revision: str | None = None
    pinned_snapshot_path: str | None = None
    if revision_pin_file is not None:
        pin_path = Path(revision_pin_file)
        if pin_path.is_file():
            try:
                pin_data = json.loads(pin_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Corrupt HF checkpoint revision pin file {pin_path}: {exc}") from exc
            if not isinstance(pin_data, dict) or pin_data.get("repo_id") != ckpt or not pin_data.get("revision"):
                raise RuntimeError(
                    f"HF checkpoint revision pin mismatch in {pin_path}: expected repo_id={ckpt!r}, found {pin_data!r}."
                )
            pinned_revision = str(pin_data["revision"])
            pinned_snapshot_path = str(pin_data.get("snapshot_path") or "")
        elif has_existing_outputs:
            raise RuntimeError(
                f"Existing inference outputs were found without a pinned HuggingFace revision ({pin_path}). "
                f"Refusing to resume {ckpt!r} because mixing different Hub revisions would invalidate the sweep; "
                "clear the output directory or restore the revision pin."
            )

    venv_dir = (
        Path(cosmos3_venv)
        if cosmos3_venv is not None
        else Path(os.environ.get("COSMOS3_UV_ENV", str(_ACTIVE_CONFIG["COSMOS3_UV_ENV"])))
    )
    py_exe = venv_dir / "bin" / "python"
    if not (py_exe.is_file() and os.access(py_exe, os.X_OK)):
        raise FileNotFoundError(f"Cosmos3 Python interpreter is missing or not executable: {py_exe}")

    hf_home = os.environ.get("HF_HOME") or str(_ACTIVE_CONFIG.get("HF_HOME", ""))
    hf_env = _clean_subprocess_env({"HF_HOME": hf_home} if hf_home else None)

    def _download_snapshot(target_rev: str | None) -> Path:
        res = subprocess.run(
            [
                str(py_exe),
                "-c",
                (
                    "import os, sys; from huggingface_hub import snapshot_download; "
                    "kwargs = {'repo_id': sys.argv[1], 'token': os.environ.get('HF_TOKEN') or None}; "
                    "rev = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None; "
                    "kwargs.update({'revision': rev} if rev else {}); "
                    "print(snapshot_download(**kwargs))"
                ),
                ckpt,
                target_rev or "",
            ],
            env=hf_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to download HuggingFace checkpoint {ckpt!r} via {py_exe}: "
                f"{res.stderr.strip() or res.stdout.strip()}"
            )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError(f"snapshot_download({ckpt!r}) produced no local snapshot path.")
        resolved = _realpath_strict(lines[-1], f"HuggingFace snapshot for {ckpt}")
        if not resolved.is_dir():
            raise RuntimeError(f"snapshot_download({ckpt!r}) returned non-directory path: {resolved}")
        return resolved

    def _read_pin(path: Path) -> tuple[str, str]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Corrupt HF checkpoint revision pin file {path}: {exc}") from exc
        if not isinstance(data, dict) or data.get("repo_id") != ckpt or not data.get("revision"):
            raise RuntimeError(
                f"HF checkpoint revision pin mismatch in {path}: expected repo_id={ckpt!r}, found {data!r}."
            )
        return str(data["revision"]), str(data.get("snapshot_path") or "")

    snap_dir = _download_snapshot(pinned_revision)
    resolved_rev = snap_dir.name
    if revision_pin_file is not None:
        pin_path = Path(revision_pin_file)
        if pinned_revision is not None:
            if resolved_rev != pinned_revision and (not pinned_snapshot_path or str(snap_dir) != pinned_snapshot_path):
                raise RuntimeError(
                    f"HuggingFace checkpoint {ckpt!r} resolved to revision {resolved_rev!r} ({snap_dir}), "
                    f"conflicting with pinned revision {pinned_revision!r} ({pinned_snapshot_path}) in {pin_path}."
                )
        else:
            pin_path.parent.mkdir(parents=True, exist_ok=True)
            payload = (
                json.dumps(
                    {"repo_id": ckpt, "revision": resolved_rev, "snapshot_path": str(snap_dir)},
                    indent=2,
                )
                + "\n"
            )
            tmp_pin = pin_path.parent / f".{pin_path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}"
            lock_path = pin_path.parent / f".{pin_path.name}.lock"
            published = False
            with lock_path.open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    if not pin_path.exists():
                        tmp_pin.write_text(payload, encoding="utf-8")
                        try:
                            os.link(tmp_pin, pin_path)
                            published = True
                        except FileExistsError:
                            published = False
                        except OSError:
                            os.replace(tmp_pin, pin_path)
                            published = True
                finally:
                    tmp_pin.unlink(missing_ok=True)
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

            if not published:
                # Lost an exclusive initial-publication race: adopt the winning revision atomically.
                winning_rev, winning_snap = _read_pin(pin_path)
                if resolved_rev != winning_rev and (not winning_snap or str(snap_dir) != winning_snap):
                    snap_dir = _download_snapshot(winning_rev)
                    if snap_dir.name != winning_rev and (not winning_snap or str(snap_dir) != winning_snap):
                        raise RuntimeError(
                            f"HuggingFace checkpoint {ckpt!r} resolved to revision {snap_dir.name!r} ({snap_dir}), "
                            f"conflicting with winning pinned revision {winning_rev!r} in {pin_path}."
                        )
    return str(snap_dir)


def _initial_cwd_physical() -> Path:
    if "INITIAL_CWD_PHYSICAL" in _ACTIVE_CONFIG:
        return Path(_ACTIVE_CONFIG["INITIAL_CWD_PHYSICAL"])
    return _realpath_strict(Path(os.environ.get("_PAIBENCH_C_INITIAL_CWD", os.getcwd())), "initial working directory")


def validate_venv_paths(
    cosmos3_venv: Path,
    eval_venv: Path,
    protected_dirs: list[Path],
) -> None:
    initial_cwd = _initial_cwd_physical()
    resolved_venvs: list[tuple[str, Path]] = []
    for label, venv in (("COSMOS3_UV_ENV", cosmos3_venv), ("PAIBENCH_UV_ENV", eval_venv)):
        if venv.is_symlink():
            raise RuntimeError(f"{label}={venv} must not be a symlink.")
        if venv.exists() and not venv.is_dir():
            raise RuntimeError(f"{label}={venv} exists and is not a directory.")
        venv_phys = (
            _realpath_strict(venv, label)
            if venv.exists()
            else _resolve_parent_preserving_leaf(venv, initial_cwd, label)
        )
        resolved_venvs.append((label, venv_phys))

    c_phys, e_phys = resolved_venvs[0][1], resolved_venvs[1][1]
    if c_phys == e_phys or c_phys.is_relative_to(e_phys) or e_phys.is_relative_to(c_phys):
        raise ValueError(
            f"COSMOS3_UV_ENV ({c_phys}) and PAIBENCH_UV_ENV ({e_phys}) must be distinct, non-nested directories."
        )

    canonical_protected: list[Path] = []
    for prot in protected_dirs:
        canonical_protected.append(prot)
        try:
            phys_prot = _canonical_protected_path(prot, initial_cwd, "protected directory")
            if phys_prot != prot:
                canonical_protected.append(phys_prot)
        except RuntimeError:
            pass

    for label, venv_phys in resolved_venvs:
        for prot in canonical_protected:
            if venv_phys == prot or prot.is_relative_to(venv_phys):
                raise ValueError(f"{label}={venv_phys} overlaps or contains protected directory {prot}.")


def _parse_cvd_tokens(raw_cvd: str) -> list[str]:
    tokens = [tok.strip() for tok in raw_cvd.split(",")]
    if not tokens or any(tok == "" for tok in tokens):
        raise ValueError(f"Invalid CUDA_VISIBLE_DEVICES={raw_cvd!r}: empty device token.")
    seen: set[str] = set()
    for tok in tokens:
        if not (tok.isdigit() or _GPU_UUID_RE.match(tok) or _MIG_UUID_RE.match(tok)):
            raise ValueError(
                f"Invalid CUDA_VISIBLE_DEVICES token {tok!r}; "
                "expected non-negative integer ordinal, GPU-<uuid>, or MIG-<uuid>."
            )
        if tok in seen:
            raise ValueError(f"Duplicate GPU token {tok!r} in CUDA_VISIBLE_DEVICES={raw_cvd!r}.")
        seen.add(tok)
    return tokens


def _probe_torch_cuda_count(python_exe: Path, cvd_value: str | None) -> int:
    if not (python_exe.is_file() and os.access(python_exe, os.X_OK)):
        raise FileNotFoundError(f"GPU probe interpreter is missing or not executable: {python_exe}")
    env = _clean_subprocess_env({"CUDA_VISIBLE_DEVICES": cvd_value})
    res = subprocess.run(
        [
            str(python_exe),
            "-c",
            "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"CUDA runtime check via {python_exe} failed (CUDA_VISIBLE_DEVICES={cvd_value!r}): "
            f"{res.stderr.strip() or res.stdout.strip()}"
        )
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"CUDA runtime check via {python_exe} produced no device count.")
    return int(lines[-1])


def resolve_gpu_selection(*, python_exe: Path | None = None, verify_runtime: bool = True) -> list[str]:
    req_raw = _env_nonempty("COSMOS3_NUM_GPUS") or "4"
    try:
        cap = int(req_raw)
    except ValueError as exc:
        raise ValueError(f"COSMOS3_NUM_GPUS={req_raw!r} must be a positive integer.") from exc
    if cap <= 0:
        raise ValueError(f"COSMOS3_NUM_GPUS={cap} must be > 0.")

    user_present = os.environ.get("_PAIBENCH_C_USER_CVD_PRESENT") == "1"
    user_raw = os.environ.get("_PAIBENCH_C_USER_CVD_VALUE", "")

    if not verify_runtime:
        if user_present:
            if user_raw.strip() in {"", "-1", "NoDevFiles"}:
                return []
            return _parse_cvd_tokens(user_raw)[:cap]
        return []

    if python_exe is None or not (python_exe.is_file() and os.access(python_exe, os.X_OK)):
        raise FileNotFoundError(f"GPU probe interpreter is missing or not executable: {python_exe}")

    if user_present:
        if user_raw.strip() in {"", "-1", "NoDevFiles"}:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES={user_raw!r} explicitly disables all GPUs.")
        tokens = _parse_cvd_tokens(user_raw)
        visible_n = _probe_torch_cuda_count(python_exe, ",".join(tokens))
        if visible_n < 1 or visible_n != len(tokens):
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES={','.join(tokens)!r} requested {len(tokens)} device(s), "
                f"but Torch reports {visible_n} visible CUDA device(s)."
            )
        selected = tokens[:cap]
    else:
        avail_n = _probe_torch_cuda_count(python_exe, None)
        if avail_n <= 0:
            raise RuntimeError("Zero CUDA devices visible in runtime probe.")
        selected = [str(i) for i in range(min(avail_n, cap))]

    os.environ["EFFECTIVE_NUM_GPUS"] = str(len(selected))
    return selected


def protected_venv_dirs(
    *,
    initial_cwd: Path | None = None,
    notebook_root: Path | None = None,
    dataset_root: Path | None = None,
    output_root: Path | None = None,
    eval_root: Path | None = None,
    cosmos3_repo: Path | None = None,
) -> list[Path]:
    cfg = _ACTIVE_CONFIG
    repo_val = cosmos3_repo or (
        Path(os.environ["COSMOS3_REPO"]) if os.environ.get("COSMOS3_REPO") else cfg.get("COSMOS3_REPO")
    )
    eval_val = eval_root or (
        Path(os.environ["PAIBENCH_EVAL_ROOT"])
        if os.environ.get("PAIBENCH_EVAL_ROOT")
        else cfg.get("PAIBENCH_EVAL_ROOT")
    )
    return [
        Path("/"),
        _realpath_strict(Path.home(), "HOME"),
        initial_cwd if initial_cwd is not None else _initial_cwd_physical(),
        notebook_root if notebook_root is not None else Path(cfg["PAIBENCH_C_NOTEBOOK_ROOT"]),
        dataset_root if dataset_root is not None else Path(cfg["PAIBENCH_C_DATASET_ROOT"]),
        output_root if output_root is not None else Path(cfg["PAIBENCH_C_OUTPUT_ROOT"]),
        Path(eval_val),
        Path(repo_val),
    ]


def compute_config_epoch(
    *,
    cosmos3_repo: Path | None = None,
    notebook_root: Path | None = None,
    dataset_root: Path | None = None,
    output_root: Path | None = None,
    checkpoint: str | None = None,
    checkpoint_slug: str | None = None,
    demo_task_id: str | None = None,
    demo_num_tasks: int | None = None,
    demo_modality: str | None = None,
) -> str:
    cfg = _ACTIVE_CONFIG
    repo_val = cosmos3_repo or (
        Path(os.environ["COSMOS3_REPO"]) if os.environ.get("COSMOS3_REPO") else cfg["COSMOS3_REPO"]
    )
    payload = json.dumps(
        {
            "cosmos3_repo": str(repo_val),
            "notebook_root": str(notebook_root if notebook_root is not None else cfg["PAIBENCH_C_NOTEBOOK_ROOT"]),
            "dataset_root": str(dataset_root if dataset_root is not None else cfg["PAIBENCH_C_DATASET_ROOT"]),
            "output_root": str(output_root if output_root is not None else cfg["PAIBENCH_C_OUTPUT_ROOT"]),
            "checkpoint": checkpoint if checkpoint is not None else cfg["CHECKPOINT"],
            "checkpoint_slug": checkpoint_slug if checkpoint_slug is not None else cfg["CHECKPOINT_SLUG"],
            "demo_task_id": demo_task_id if demo_task_id is not None else cfg["DEMO_TASK_ID"],
            "demo_num_tasks": demo_num_tasks if demo_num_tasks is not None else cfg["DEMO_NUM_TASKS"],
            "demo_modality": demo_modality if demo_modality is not None else cfg["DEMO_MODALITY"],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def sync_active_config(**updates: Any) -> None:
    """Update active module config entries (used when notebook cells mutate COSMOS3_REPO / PAIBENCH_EVAL_ROOT)."""
    _ACTIVE_CONFIG.update(updates)


def _reset_downstream_stage_handoffs() -> None:
    os.environ["DEMO_READY"] = "invalid"
    os.environ["DEMO_EVAL_READY"] = "invalid"
    for key in (
        "DEMO_INPUT",
        "DEMO_OUTPUT_DIR",
        "DEMO_RUN_DIR",
        "DEMO_HANDOFF_EPOCH",
        "DEMO_HANDOFF_CHECKPOINT",
        "DEMO_EVAL_HANDOFF_EPOCH",
    ):
        os.environ.pop(key, None)
    for mod in ("EDGE", "BLUR", "DEPTH", "SEG"):
        os.environ[f"{mod}_FULL_STATE"] = "invalid"
        for suf in (
            "FULL_INPUT",
            "FULL_OUTPUT_DIR",
            "FULL_MODALITY_DIR",
            "VIDEOS_DIR",
            "HANDOFF_EPOCH",
            "HANDOFF_CHECKPOINT",
        ):
            os.environ.pop(f"{mod}_{suf}", None)


def _bootstrap_cli_tools(cache_root: Path) -> None:
    local_bin_dir = cache_root / "bin"
    local_bin_dir.mkdir(parents=True, exist_ok=True)
    for extra_bin in (local_bin_dir, Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        if extra_bin.is_dir() and str(extra_bin) not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{extra_bin}{os.pathsep}{os.environ.get('PATH', '')}"

    if _env_nonempty("PAIBENCH_C_SKIP_TOOL_BOOTSTRAP") == "1":
        return

    if shutil.which("uv") is None:
        print(f"uv not found on PATH — installing into {local_bin_dir} ...")
        subprocess.run(
            ["sh", "-c", "curl -LsSf https://astral.sh/uv/0.11.29/install.sh | sh"],
            check=True,
            env={
                **os.environ,
                "UV_INSTALL_DIR": str(local_bin_dir),
                "UV_NO_MODIFY_PATH": "1",
            },
        )
        if (local_bin_dir / "bin").is_dir():
            os.environ["PATH"] = f"{local_bin_dir / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
        if shutil.which("uv") is None:
            raise RuntimeError(f"uv installation succeeded but uv is still not on PATH ({os.environ.get('PATH')}).")

    if shutil.which("git-lfs") is None:
        arch = "amd64" if platform.machine() == "x86_64" else "arm64"
        lfs_ver = "3.6.1"
        lfs_url = (
            f"https://github.com/git-lfs/git-lfs/releases/download/v{lfs_ver}/git-lfs-linux-{arch}-v{lfs_ver}.tar.gz"
        )
        print(f"git-lfs not found on PATH — downloading static binary ({lfs_ver}) ...")
        subprocess.run(
            [
                "bash",
                "-c",
                'curl -LsSf "$_LFS_URL" | tar -xz -C "$_LFS_BIN_DIR" --strip-components=1 "git-lfs-${_LFS_VER}/git-lfs" 2>/dev/null '
                '|| curl -LsSf "$_LFS_URL" | tar -xz -C "$_LFS_BIN_DIR" --wildcards --strip-components=1 "*/git-lfs"',
            ],
            check=True,
            env={
                **os.environ,
                "_LFS_URL": lfs_url,
                "_LFS_BIN_DIR": str(local_bin_dir),
                "_LFS_VER": lfs_ver,
            },
        )
        (local_bin_dir / "git-lfs").chmod(0o755)
        if shutil.which("git-lfs") is None:
            raise RuntimeError("git-lfs installation failed; install git-lfs manually (https://git-lfs.com/).")


def configure_environment(*, cli_root: str | Path | None = None, verbose: bool = True) -> dict[str, Any]:
    """Anchor paths, validate venv/checkpoint/GPU config, export env vars, and update active config."""
    _reset_downstream_stage_handoffs()

    os.environ.setdefault("_PAIBENCH_C_INITIAL_CWD", os.getcwd())
    if "_PAIBENCH_C_USER_CVD_PRESENT" not in os.environ:
        os.environ["_PAIBENCH_C_USER_CVD_PRESENT"] = "1" if "CUDA_VISIBLE_DEVICES" in os.environ else "0"
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            os.environ["_PAIBENCH_C_USER_CVD_VALUE"] = os.environ["CUDA_VISIBLE_DEVICES"]

    initial_cwd = Path(os.environ["_PAIBENCH_C_INITIAL_CWD"])
    initial_cwd_physical = _realpath_strict(initial_cwd, "initial working directory")
    discovery_start = (
        Path(cli_root) if (cli_root is not None and _env_nonempty("PAIBENCH_C_ROOT") is None) else initial_cwd_physical
    )

    notebook_root = resolve_paibench_c_root(discovery_start, initial_cwd_physical)
    notebook_file = notebook_root / "run_with_cosmos_framework.ipynb"
    cosmos_root = (
        _owning_root_for_recipe(notebook_root)
        or find_repo_root(notebook_root)
        or find_repo_root(initial_cwd_physical)
        or notebook_root
    )

    raw_cosmos3_repo = _env_nonempty("COSMOS3_REPO")
    cosmos3_repo = (
        prepare_framework_repo_path(raw_cosmos3_repo, initial_cwd_physical)
        if raw_cosmos3_repo is not None
        else default_framework_repo(cosmos_root)
    )
    cosmos3_git_url = _env_nonempty("COSMOS3_GIT_URL") or "https://github.com/NVIDIA/cosmos-framework.git"
    cosmos3_uv_group = _env_nonempty("COSMOS3_UV_GROUP") or "cu130-train"

    cache_root = _resolve_parent_preserving_leaf(
        _env_nonempty("COSMOS3_CACHE_ROOT") or (notebook_root / ".cache"),
        initial_cwd_physical,
        "COSMOS3_CACHE_ROOT",
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    uv_cache_dir = _resolve_parent_preserving_leaf(
        _env_nonempty("UV_CACHE_DIR") or (cache_root / "uv"),
        initial_cwd_physical,
        "UV_CACHE_DIR",
    )
    hf_home = _resolve_parent_preserving_leaf(
        _env_nonempty("HF_HOME") or (cache_root / "huggingface"),
        initial_cwd_physical,
        "HF_HOME",
    )
    triton_cache_dir = _resolve_parent_preserving_leaf(
        _env_nonempty("TRITON_CACHE_DIR") or (cache_root / "triton"),
        initial_cwd_physical,
        "TRITON_CACHE_DIR",
    )
    torch_home = _resolve_parent_preserving_leaf(
        _env_nonempty("TORCH_HOME") or (cache_root / "torch"),
        initial_cwd_physical,
        "TORCH_HOME",
    )

    dataset_root = _resolve_parent_preserving_leaf(
        _env_nonempty("PAIBENCH_C_DATASET_ROOT") or (notebook_root / "physical-ai-bench-conditional-generation"),
        initial_cwd_physical,
        "PAIBENCH_C_DATASET_ROOT",
    )
    output_root = _resolve_parent_preserving_leaf(
        _env_nonempty("PAIBENCH_C_OUTPUT_ROOT") or (notebook_root / "outputs"),
        initial_cwd_physical,
        "PAIBENCH_C_OUTPUT_ROOT",
    )
    if output_root.is_symlink():
        raise RuntimeError(f"PAIBENCH_C_OUTPUT_ROOT={output_root} must not be a symlink.")
    output_root.mkdir(parents=True, exist_ok=True)
    output_root = _realpath_strict(output_root, "PAIBENCH_C_OUTPUT_ROOT")

    eval_root = _resolve_parent_preserving_leaf(
        _env_nonempty("PAIBENCH_EVAL_ROOT") or (notebook_root / "physical-ai-bench" / "conditional_generation"),
        initial_cwd_physical,
        "PAIBENCH_EVAL_ROOT",
    )

    default_venv_base = _resolve_parent_preserving_leaf(
        Path(_env_nonempty("TMPDIR") or "/tmp") / f"paibench-{os.getuid()}",
        initial_cwd_physical,
        "default venv root",
    )
    cosmos3_venv_base = _resolve_parent_preserving_leaf(
        _env_nonempty("COSMOS3_VENV_ROOT") or default_venv_base,
        initial_cwd_physical,
        "COSMOS3_VENV_ROOT",
    )
    paibench_venv_base = _resolve_parent_preserving_leaf(
        _env_nonempty("PAIBENCH_VENV_ROOT") or default_venv_base,
        initial_cwd_physical,
        "PAIBENCH_VENV_ROOT",
    )
    cosmos3_uv_env = _resolve_parent_preserving_leaf(
        _env_nonempty("UV_PROJECT_ENVIRONMENT")
        or _env_nonempty("COSMOS3_UV_ENV")
        or (cosmos3_venv_base / "cosmos3-venv"),
        initial_cwd_physical,
        "COSMOS3_UV_ENV",
    )
    paibench_uv_env = _resolve_parent_preserving_leaf(
        _env_nonempty("PAIBENCH_UV_ENV") or (paibench_venv_base / "eval-venv"),
        initial_cwd_physical,
        "PAIBENCH_UV_ENV",
    )

    _ACTIVE_CONFIG["INITIAL_CWD_PHYSICAL"] = initial_cwd_physical
    prot_dirs = protected_venv_dirs(
        initial_cwd=initial_cwd_physical,
        notebook_root=notebook_root,
        dataset_root=dataset_root,
        output_root=output_root,
        eval_root=eval_root,
        cosmos3_repo=cosmos3_repo,
    )
    validate_venv_paths(cosmos3_uv_env, paibench_uv_env, prot_dirs)

    checkpoint, checkpoint_slug = resolve_checkpoint(
        _env_nonempty("PAIBENCH_C_CHECKPOINT"),
        initial_cwd_physical,
        output_root,
    )

    tasks_file = notebook_root / "assets" / "tasks.json"
    specs_dir = notebook_root / "specs"
    patches_dir = notebook_root / "patches"
    hf_url = (
        _env_nonempty("PAIBENCH_C_HF_URL")
        or "https://huggingface.co/datasets/shi-labs/physical-ai-bench-conditional-generation"
    )

    demo_task_id = _env_nonempty("PAIBENCH_C_DEMO_TASK") or _env_nonempty("PAIBENCH_C_DEMO_TASK_ID") or "task_0000"
    demo_num_tasks = int(_env_nonempty("PAIBENCH_C_DEMO_NUM_TASKS") or "1")
    if not (1 <= demo_num_tasks <= 150):
        raise ValueError(
            f"PAIBENCH_C_DEMO_NUM_TASKS={demo_num_tasks} out of bounds; expected 1 <= DEMO_NUM_TASKS <= 150."
        )
    demo_modality = _env_nonempty("PAIBENCH_C_DEMO_MODALITY") or "edge"
    if demo_modality not in {"edge", "blur", "depth", "seg"}:
        raise ValueError(f"Unsupported PAIBENCH_C_DEMO_MODALITY={demo_modality!r}.")

    max_tasks_per_worker = int(_env_nonempty("PAIBENCH_C_MAX_TASKS_PER_WORKER") or "150")
    if not (1 <= max_tasks_per_worker <= 150):
        raise ValueError(f"PAIBENCH_C_MAX_TASKS_PER_WORKER={max_tasks_per_worker} out of bounds; expected 1..150.")

    preview_gpu_ids = resolve_gpu_selection(verify_runtime=False)
    cosmos3_num_gpus = _env_nonempty("COSMOS3_NUM_GPUS") or "4"

    config_epoch_id = compute_config_epoch(
        cosmos3_repo=cosmos3_repo,
        notebook_root=notebook_root,
        dataset_root=dataset_root,
        output_root=output_root,
        checkpoint=checkpoint,
        checkpoint_slug=checkpoint_slug,
        demo_task_id=demo_task_id,
        demo_num_tasks=demo_num_tasks,
        demo_modality=demo_modality,
    )

    _bootstrap_cli_tools(cache_root)

    checkout_failed_marker = failure_marker_path(cache_root, "checkout_failed", cosmos3_repo)
    dataset_failed_marker = failure_marker_path(cache_root, "dataset_download_failed", dataset_root)
    cosmos3_repo_canon = str(_canonical_protected_path(cosmos3_repo, initial_cwd_physical, "COSMOS3_REPO"))
    dataset_root_canon = str(_canonical_protected_path(dataset_root, initial_cwd_physical, "PAIBENCH_C_DATASET_ROOT"))

    cfg: dict[str, Any] = {
        "INITIAL_CWD": initial_cwd,
        "INITIAL_CWD_PHYSICAL": initial_cwd_physical,
        "PAIBENCH_C_NOTEBOOK_ROOT": notebook_root,
        "PAIBENCH_C_ROOT": notebook_root,
        "PAIBENCH_C_NOTEBOOK_FILE": notebook_file,
        "COSMOS_ROOT": cosmos_root,
        "COSMOS3_REPO": cosmos3_repo,
        "COSMOS3_REPO_CANON": cosmos3_repo_canon,
        "COSMOS3_GIT_URL": cosmos3_git_url,
        "COSMOS3_UV_GROUP": cosmos3_uv_group,
        "COSMOS3_CACHE_ROOT": cache_root,
        "UV_CACHE_DIR": uv_cache_dir,
        "HF_HOME": hf_home,
        "TRITON_CACHE_DIR": triton_cache_dir,
        "TORCH_HOME": torch_home,
        "PAIBENCH_C_DATASET_ROOT": dataset_root,
        "PAIBENCH_C_DATASET_ROOT_CANON": dataset_root_canon,
        "PAIBENCH_C_OUTPUT_ROOT": output_root,
        "PAIBENCH_EVAL_ROOT": eval_root,
        "COSMOS3_UV_ENV": cosmos3_uv_env,
        "PAIBENCH_UV_ENV": paibench_uv_env,
        "CHECKPOINT": checkpoint,
        "CHECKPOINT_SLUG": checkpoint_slug,
        "TASKS_FILE": tasks_file,
        "PROMPTS_FILE": tasks_file,
        "SPECS_DIR": specs_dir,
        "PATCHES_DIR": patches_dir,
        "PAIBENCH_C_HF_URL": hf_url,
        "DEMO_TASK_ID": demo_task_id,
        "DEMO_NUM_TASKS": demo_num_tasks,
        "DEMO_MODALITY": demo_modality,
        "MAX_TASKS_PER_WORKER": max_tasks_per_worker,
        "PREVIEW_GPU_IDS": preview_gpu_ids,
        "COSMOS3_NUM_GPUS": cosmos3_num_gpus,
        "CONFIG_EPOCH_ID": config_epoch_id,
        "CHECKOUT_FAILED_MARKER": checkout_failed_marker,
        "DATASET_FAILED_MARKER": dataset_failed_marker,
    }
    _ACTIVE_CONFIG.clear()
    _ACTIVE_CONFIG.update(cfg)

    # NOTE: Do NOT export UV_PROJECT_ENVIRONMENT globally (scoped per uv command)
    # and do NOT invent a synthetic CUDA_VISIBLE_DEVICES when the caller left it unset.
    os.environ.update(
        {
            "COSMOS_ROOT": str(cosmos_root),
            "COSMOS3_REPO": str(cosmos3_repo),
            "COSMOS3_REPO_CANON": cosmos3_repo_canon,
            "COSMOS3_GIT_URL": cosmos3_git_url,
            "COSMOS3_UV_GROUP": cosmos3_uv_group,
            "COSMOS3_UV_ENV": str(cosmos3_uv_env),
            "PAIBENCH_UV_ENV": str(paibench_uv_env),
            "COSMOS3_CACHE_ROOT": str(cache_root),
            "CHECKOUT_FAILED_MARKER": str(checkout_failed_marker),
            "DATASET_FAILED_MARKER": str(dataset_failed_marker),
            "PAIBENCH_C_DATASET_ROOT_CANON": dataset_root_canon,
            "UV_CACHE_DIR": str(uv_cache_dir),
            "HF_HOME": str(hf_home),
            "TRITON_CACHE_DIR": str(triton_cache_dir),
            "TORCH_HOME": str(torch_home),
            "PAIBENCH_C_ROOT": str(notebook_root),
            "PAIBENCH_C_NOTEBOOK_FILE": str(notebook_file),
            "PAIBENCH_C_DATASET_ROOT": str(dataset_root),
            "PAIBENCH_C_OUTPUT_ROOT": str(output_root),
            "PAIBENCH_EVAL_ROOT": str(eval_root),
            "PAIBENCH_C_HF_URL": hf_url,
            "PAIBENCH_C_CHECKPOINT": checkpoint,
            "PAIBENCH_C_CHECKPOINT_SLUG": checkpoint_slug,
            "PAIBENCH_C_MAX_TASKS_PER_WORKER": str(max_tasks_per_worker),
            "COSMOS3_NUM_GPUS": cosmos3_num_gpus,
            "UV_HTTP_TIMEOUT": _env_nonempty("UV_HTTP_TIMEOUT") or "300",
            "UV_EXTRA_INDEX_URL": _env_nonempty("UV_EXTRA_INDEX_URL") or "https://pypi.org/simple",
            "PYTHONUNBUFFERED": "1",
            "CONFIG_EPOCH_ID": config_epoch_id,
        }
    )
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    os.environ.setdefault("GIT_CONFIG_COUNT", "1")
    os.environ.setdefault("GIT_CONFIG_KEY_0", "safe.directory")
    os.environ.setdefault("GIT_CONFIG_VALUE_0", "*")

    if verbose:
        print(f"PAIBENCH_C_NOTEBOOK_ROOT = {notebook_root}")
        print(f"COSMOS3_REPO             = {cosmos3_repo}")
        print(f"COSMOS3_UV_ENV           = {cosmos3_uv_env}  (group={cosmos3_uv_group})")
        print(f"PAIBENCH_UV_ENV          = {paibench_uv_env}")
        print(f"PAIBENCH_C_DATASET_ROOT  = {dataset_root}")
        print(f"PAIBENCH_C_OUTPUT_ROOT   = {output_root}")
        print(f"CHECKPOINT               = {checkpoint}  (output_slug={checkpoint_slug})")
        print(f"GPU cap / caller mask    = cap={cosmos3_num_gpus}  preview={preview_gpu_ids or '(auto at runtime)'}")

    return cfg


def export_config_namespace(*, cli_root: str | Path | None = None, verbose: bool = True) -> dict[str, Any]:
    """Configure environment and return the full config + discovery namespace for notebook Cell 2."""
    cfg = configure_environment(cli_root=cli_root, verbose=verbose)
    cfg.update(
        {
            "MAX_CP_SIZE": MAX_CP_SIZE,
            "REGISTERED_CHECKPOINT_NAMES": REGISTERED_CHECKPOINT_NAMES,
            "REGISTERED_HF_REPO_TO_NAME": REGISTERED_HF_REPO_TO_NAME,
            "_canonical_protected_path": _canonical_protected_path,
            "_clean_subprocess_env": _clean_subprocess_env,
            "_env_nonempty": _env_nonempty,
            "_owning_root_for_recipe": _owning_root_for_recipe,
            "_realpath_strict": _realpath_strict,
            "_resolve_parent_preserving_leaf": _resolve_parent_preserving_leaf,
            "compute_config_epoch": compute_config_epoch,
            "configure_environment": configure_environment,
            "default_framework_repo": default_framework_repo,
            "ensure_framework_checkout": ensure_framework_checkout,
            "failure_marker_path": failure_marker_path,
            "find_repo_root": find_repo_root,
            "is_framework_checkout": is_framework_checkout,
            "is_paibench_c_dir": is_paibench_c_dir,
            "materialize_inference_checkpoint": materialize_inference_checkpoint,
            "prepare_framework_repo_path": prepare_framework_repo_path,
            "protected_venv_dirs": protected_venv_dirs,
            "resolve_checkpoint": resolve_checkpoint,
            "resolve_gpu_selection": resolve_gpu_selection,
            "resolve_paibench_c_root": resolve_paibench_c_root,
            "sync_active_config": sync_active_config,
            "validate_venv_paths": validate_venv_paths,
        }
    )
    return cfg


def export_helpers_namespace() -> dict[str, Any]:
    """Return the helper function and constant namespace for notebook Cell 15."""
    return {
        "ALL_MODALITIES": ALL_MODALITIES,
        "EVAL_ZIP_WEIGHT_RELPATHS": EVAL_ZIP_WEIGHT_RELPATHS,
        "LFS_POINTER_PREFIX": LFS_POINTER_PREFIX,
        "MIN_EVAL_WEIGHT_BYTES": MIN_EVAL_WEIGHT_BYTES,
        "MIN_VALID_VIDEO_BYTES": MIN_VALID_VIDEO_BYTES,
        "MODALITY_CONTROL_KEY": MODALITY_CONTROL_KEY,
        "NUM_FRAMES": NUM_FRAMES,
        "VISION_PATH_MODALITIES": VISION_PATH_MODALITIES,
        "assert_no_upstream_failures": assert_no_upstream_failures,
        "build_input_jsonl": build_input_jsonl,
        "build_v2v_row": build_v2v_row,
        "collect_outputs": collect_outputs,
        "ensure_paibench_evaluator": ensure_paibench_evaluator,
        "ensure_safe_venv_target": ensure_safe_venv_target,
        "is_lfs_pointer": is_lfs_pointer,
        "load_modality_spec": load_modality_spec,
        "load_tasks_by_id": load_tasks_by_id,
        "materialize_inference_checkpoint": materialize_inference_checkpoint,
        "prepare_worker_chunks": prepare_worker_chunks,
        "require_materialized_file": require_materialized_file,
        "run_modality_evaluation": run_modality_evaluation,
        "run_sharded_modality_workers": run_sharded_modality_workers,
        "run_standalone_full_evaluation": run_standalone_full_evaluation,
        "validate_video_coverage": validate_video_coverage,
        "verify_dataset_inputs_ready": verify_dataset_inputs_ready,
        "verify_evaluator_checkpoints": verify_evaluator_checkpoints,
        "verify_safetensors_framing": verify_safetensors_framing,
        "verify_zip_weight_file": verify_zip_weight_file,
    }


def load_tasks_by_id(tasks_file: Path | None = None) -> dict[str, dict]:
    if tasks_file is None:
        tasks_file = Path(_ACTIVE_CONFIG["TASKS_FILE"])
    rows = json.loads(Path(tasks_file).read_text(encoding="utf-8"))
    by_id = {row["task_id"]: row for row in rows}
    if len(rows) != 600 or len(by_id) != 600:
        raise RuntimeError(f"Expected 600 unique tasks in {tasks_file}, got {len(rows)} rows ({len(by_id)} unique).")
    return by_id


def export_prompts(output_dir: Path) -> None:
    """Extract the exact generation prompts shipped with this recipe, keyed by task ID."""
    tasks = load_tasks_by_id(Path(__file__).resolve().parent / "assets" / "tasks.json")
    for task_id, entry in tasks.items():
        if not re.fullmatch(r"task_[0-9]{4}", task_id) or not isinstance(json.loads(entry["prompt"]), dict):
            raise ValueError(f"Invalid task ID or structured prompt for {task_id!r}")

    output_dir.mkdir(parents=True, exist_ok=False)
    for task_id, entry in tasks.items():
        task_dir = output_dir / task_id
        task_dir.mkdir()
        (task_dir / "prompt.json").write_text(entry["prompt"], encoding="utf-8")


def is_lfs_pointer(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            head = fh.read(64)
        return head.startswith(LFS_POINTER_PREFIX)
    except OSError:
        return False


def require_materialized_file(path: Path, label: str = "file", *, min_bytes: int = 1) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {label}: {path}")
    if is_lfs_pointer(path):
        raise RuntimeError(f"Unpulled Git LFS pointer detected for {label}: {path}")
    sz = path.stat().st_size
    if sz < min_bytes:
        raise RuntimeError(
            f"{label} at {path} is too small ({sz} bytes < {min_bytes} bytes); incomplete or corrupt file."
        )


def assert_no_upstream_failures(
    cache_root: Path | None = None,
    *,
    cosmos3_repo: Path | None = None,
    dataset_root: Path | None = None,
) -> None:
    croot = Path(cache_root) if cache_root is not None else Path(_ACTIVE_CONFIG["COSMOS3_CACHE_ROOT"])
    repo_owner = (
        Path(cosmos3_repo)
        if cosmos3_repo is not None
        else Path(os.environ.get("COSMOS3_REPO", str(_ACTIVE_CONFIG["COSMOS3_REPO"])))
    )
    ds_owner = (
        Path(dataset_root)
        if dataset_root is not None
        else Path(os.environ.get("PAIBENCH_C_DATASET_ROOT", str(_ACTIVE_CONFIG["PAIBENCH_C_DATASET_ROOT"])))
    )
    chk_marker = failure_marker_path(croot, "checkout_failed", repo_owner)
    ds_marker = failure_marker_path(croot, "dataset_download_failed", ds_owner)
    if chk_marker.exists():
        raise RuntimeError(
            f"Upstream failure marker {chk_marker} is active for {repo_owner}; fix Section 2 before proceeding."
        )
    if ds_marker.exists():
        raise RuntimeError(
            f"Upstream failure marker {ds_marker} is active for {ds_owner}; re-run Section 5 dataset download."
        )


def verify_dataset_inputs_ready(
    dataset_root: Path,
    task_ids: list[str],
    modality: str,
    *,
    require_full_mode: bool = False,
    cache_root: Path | None = None,
) -> None:
    ds_root = Path(dataset_root)
    assert_no_upstream_failures(cache_root, dataset_root=ds_root)
    marker_path = ds_root / ".paibench_dataset_ready.json"
    ds_canon = str(_canonical_protected_path(ds_root, _initial_cwd_physical(), "PAIBENCH_C_DATASET_ROOT"))
    download_pending = (
        os.environ.get("DATASET_DOWNLOAD_PENDING") == "1"
        and os.environ.get("DATASET_DOWNLOAD_PENDING_DATASET") == ds_canon
    )

    if download_pending:
        if not marker_path.is_file():
            raise RuntimeError(
                f"Dataset readiness marker {marker_path} is missing after Section 5 setup. "
                "Run Cell 11 to materialize dataset LFS files."
            )
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        marker_mode = marker.get("mode")
        if require_full_mode and marker_mode != "full":
            raise RuntimeError(
                f"Dataset at {ds_root} was prepared with DOWNLOAD_MODE={marker_mode!r}; "
                "set DOWNLOAD_MODE='full' and re-run Section 5 before launching a 600-task sweep."
            )
        if marker_mode == "demo":
            covered = set(marker.get("task_ids", []))
            missing_cov = [tid for tid in task_ids if tid not in covered]
            if missing_cov:
                raise RuntimeError(f"Dataset marker {marker_path} does not cover requested task(s): {missing_cov[:5]}.")

    tasks_by_id = load_tasks_by_id()
    for tid in task_ids:
        entry = tasks_by_id[tid]
        require_materialized_file(ds_root / entry["video_path"], f"{tid} vision_path")
        cap_path = ds_root / "captions" / f"{tid}.json"
        require_materialized_file(cap_path, f"{tid} caption json")
        json.loads(cap_path.read_text(encoding="utf-8"))
        if modality not in VISION_PATH_MODALITIES:
            ctrl_rel = entry[MODALITY_CONTROL_KEY[modality]]
            require_materialized_file(ds_root / ctrl_rel, f"{tid} {modality} control_path")


def load_modality_spec(modality: str, specs_dir: Path | None = None) -> dict:
    if modality not in MODALITY_CONTROL_KEY:
        raise ValueError(f"Unknown modality {modality!r}; expected one of {sorted(MODALITY_CONTROL_KEY)}.")
    sdir = Path(specs_dir) if specs_dir is not None else Path(_ACTIVE_CONFIG["SPECS_DIR"])
    spec_path = sdir / f"{modality}.json"
    require_materialized_file(spec_path, f"{modality} spec")
    return json.loads(spec_path.read_text(encoding="utf-8"))


def build_v2v_row(
    task_id: str,
    entry: dict,
    modality: str,
    dataset_root: Path,
    *,
    specs_dir: Path | None = None,
) -> dict:
    """Build a PAI-Bench-C JSONL sample row matching run_paibench_c.sh exactly."""
    base_spec = load_modality_spec(modality, specs_dir=specs_dir)
    base_spec.pop("prompt_path", None)
    base_spec.pop("negative_prompt_file", None)
    modality_defaults = dict(base_spec.pop(modality, {}) or {})

    ds_root = Path(dataset_root)
    vision_file = ds_root / entry["video_path"]
    require_materialized_file(vision_file, f"{task_id} vision_path")

    row = dict(base_spec)
    row.update(
        {
            "name": task_id,
            "aspect_ratio": entry["aspect_ratio"],
            "fps": entry["fps"],
            "seed": entry["seed"],
            "num_outputs": 1,
            "prompt": entry["prompt"],
            "negative_prompt": entry["negative_prompt"],
            "vision_path": str(vision_file),
        }
    )

    if modality in VISION_PATH_MODALITIES:
        modality_defaults.pop("control_path", None)
        row[modality] = modality_defaults
    else:
        ctrl_file = ds_root / entry[MODALITY_CONTROL_KEY[modality]]
        require_materialized_file(ctrl_file, f"{task_id} {modality} control_path")
        modality_defaults["control_path"] = str(ctrl_file)
        row[modality] = modality_defaults
    return row


def build_input_jsonl(
    task_ids: list[str],
    modality: str,
    dataset_root: Path,
    jsonl_path: Path,
    *,
    tasks_by_id: dict[str, dict] | None = None,
    specs_dir: Path | None = None,
) -> int:
    lookup = tasks_by_id if tasks_by_id is not None else load_tasks_by_id()
    rows = [
        build_v2v_row(
            tid,
            lookup[tid],
            modality,
            dataset_root,
            specs_dir=specs_dir,
        )
        for tid in task_ids
    ]
    jsonl_path = Path(jsonl_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{jsonl_path.name}.", suffix=".tmp", dir=str(jsonl_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for item in rows:
                fh.write(json.dumps(item) + "\n")
        os.replace(tmp_name, jsonl_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return len(rows)


def collect_outputs(
    raw_dir: Path,
    videos_dir: Path,
    *,
    expected_task_ids: list[str] | None = None,
) -> dict[str, int]:
    raw_dir = Path(raw_dir)
    videos_dir = Path(videos_dir)
    videos_dir.mkdir(parents=True, exist_ok=True)

    if expected_task_ids is not None:
        task_ids = list(expected_task_ids)
        expected_set = set(task_ids)
        for extra in videos_dir.glob("*.mp4"):
            if extra.stem not in expected_set:
                extra.unlink(missing_ok=True)
    else:
        task_ids = (
            sorted(p.name for p in raw_dir.iterdir() if p.is_dir() and re.fullmatch(r"task_\d{4}", p.name))
            if raw_dir.is_dir()
            else []
        )

    copied = 0
    reused = 0
    skipped_invalid = 0
    ready = 0

    for tid in task_ids:
        src = raw_dir / tid / "vision.mp4"
        dst = videos_dir / f"{tid}.mp4"
        dst_existed = os.path.lexists(dst)

        src_valid = (
            src.is_file()
            and not src.is_symlink()
            and not is_lfs_pointer(src)
            and src.stat().st_size >= MIN_VALID_VIDEO_BYTES
        )
        if not src_valid:
            if dst_existed:
                dst.unlink(missing_ok=True)
            if os.path.lexists(src) or dst_existed:
                skipped_invalid += 1
            continue

        src_st = src.stat()
        if dst.is_file() and not dst.is_symlink():
            dst_st = dst.stat()
            if (dst_st.st_size, dst_st.st_mtime_ns) == (src_st.st_size, src_st.st_mtime_ns):
                reused += 1
                ready += 1
                continue

        fd, tmp_name = tempfile.mkstemp(prefix=f".{tid}.", suffix=".mp4.tmp", dir=str(videos_dir))
        os.close(fd)
        try:
            shutil.copyfile(src, tmp_name)
            shutil.copystat(src, tmp_name)
            os.replace(tmp_name, dst)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        copied += 1
        ready += 1

    return {
        "ready": ready,
        "copied": copied,
        "reused": reused,
        "skipped_invalid": skipped_invalid,
    }


def _probe_writable_dir(target_dir: Path, label: str) -> None:
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".write_probe.", suffix=".tmp", dir=str(target_dir))
        os.close(fd)
        os.unlink(tmp_path)
    except OSError as exc:
        raise PermissionError(
            f"Evaluation requires writable GT cache directory {target_dir} ({label}), "
            f"because --force_recompute_gt_seg and --force_recompute_gt_depth write recomputed GT files: {exc}"
        ) from exc


def _probe_writable_existing_target(target_file: Path, label: str) -> None:
    if not os.path.lexists(target_file):
        return
    if target_file.is_symlink() or not target_file.is_file():
        raise PermissionError(f"Existing GT cache target {target_file} ({label}) must be a regular writable file.")
    try:
        with target_file.open("r+b"):
            pass
    except OSError as exc:
        raise PermissionError(
            f"Existing GT cache target {target_file} ({label}) is not writable for GT recomputation: {exc}"
        ) from exc


def validate_video_coverage(
    output_dir: Path,
    expected_task_ids: list[str],
    *,
    dataset_dir: Path | None = None,
    require_manifest: bool = False,
    require_writable_gt: bool = True,
) -> int:
    output_dir = Path(output_dir)
    videos_dir = output_dir / "videos"
    manifest_path = output_dir / "input.jsonl"
    raw_dir = output_dir / "raw"

    expected_list = list(expected_task_ids)
    expected_set = set(expected_list)
    if len(expected_list) == 0 or len(expected_set) != len(expected_list):
        raise ValueError("expected_task_ids must be non-empty and free of duplicates.")

    has_manifest = os.path.lexists(manifest_path)
    has_raw = os.path.lexists(raw_dir)
    generated_run_mode = require_manifest or has_manifest or has_raw

    if generated_run_mode:
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise RuntimeError(
                f"Generated-run provenance check failed: {manifest_path} is missing or not a regular file."
            )
        manifest_names: list[str] = []
        seen_names: set[str] = set()
        for lineno, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            name = row.get("name")
            if not isinstance(name, str) or not name:
                raise RuntimeError(f"Invalid row name at {manifest_path}:{lineno}")
            if name in seen_names:
                raise RuntimeError(f"Duplicate task {name!r} in {manifest_path}:{lineno}")
            seen_names.add(name)
            manifest_names.append(name)
        if set(manifest_names) != expected_set or len(manifest_names) != len(expected_list):
            missing_m = sorted(expected_set - set(manifest_names))
            extra_m = sorted(set(manifest_names) - expected_set)
            raise RuntimeError(
                f"Manifest {manifest_path} has {len(manifest_names)} task(s), expected {len(expected_list)} "
                f"(missing={missing_m[:5]}, unexpected={extra_m[:5]})."
            )
        if not raw_dir.is_dir() or raw_dir.is_symlink():
            raise RuntimeError(
                f"Generated-run provenance check failed: raw output directory {raw_dir} is missing or a symlink."
            )

    if not videos_dir.is_dir() or videos_dir.is_symlink():
        raise RuntimeError(f"Videos directory {videos_dir} is missing or a symlink.")

    if generated_run_mode:
        present_mp4s = {p.stem: p for p in videos_dir.glob("*.mp4")}
        unexpected_mp4s = sorted(set(present_mp4s) - expected_set)
        if unexpected_mp4s:
            raise RuntimeError(f"Unexpected prediction video(s) in {videos_dir}: {unexpected_mp4s[:5]}.")
        for tid in expected_list:
            flat_mp4 = videos_dir / f"{tid}.mp4"
            if not flat_mp4.is_file() or flat_mp4.is_symlink():
                raise RuntimeError(f"Missing prediction video: {flat_mp4}")
            require_materialized_file(flat_mp4, f"prediction video {tid}", min_bytes=MIN_VALID_VIDEO_BYTES)
            raw_mp4 = raw_dir / tid / "vision.mp4"
            if not raw_mp4.is_file() or raw_mp4.is_symlink():
                raise RuntimeError(f"Missing raw prediction video for {tid}: {raw_mp4}")
            require_materialized_file(raw_mp4, f"raw prediction video {tid}", min_bytes=MIN_VALID_VIDEO_BYTES)
            raw_st = raw_mp4.stat()
            flat_st = flat_mp4.stat()
            if (flat_st.st_size, flat_st.st_mtime_ns) != (raw_st.st_size, raw_st.st_mtime_ns):
                raise RuntimeError(f"Stale flat video {flat_mp4} does not match {raw_mp4} (re-run collect_outputs).")
    else:
        # Evaluation-only mode matches physical-ai-bench compute_metrics.py filename parsing:
        # stem.split("__")[0] maps both task_0000.mp4 and task_0000__2025.mp4 -> task_0000.
        normalized: dict[str, Path] = {}
        for mp4 in sorted(videos_dir.glob("*.mp4")):
            norm_id = mp4.stem.split("__", 1)[0]
            if norm_id in normalized:
                raise RuntimeError(
                    f"Duplicate prediction video for task {norm_id!r} in {videos_dir}: "
                    f"{normalized[norm_id].name} and {mp4.name}."
                )
            if norm_id not in expected_set:
                raise RuntimeError(f"Unexpected prediction video {mp4.name} (task {norm_id!r}) in {videos_dir}.")
            normalized[norm_id] = mp4
        for tid in expected_list:
            flat_mp4 = normalized.get(tid)
            if flat_mp4 is None or not flat_mp4.is_file() or flat_mp4.is_symlink():
                raise RuntimeError(f"Missing prediction video for {tid} in {videos_dir}")
            require_materialized_file(flat_mp4, f"prediction video {tid}", min_bytes=MIN_VALID_VIDEO_BYTES)

    if dataset_dir is not None:
        ds_dir = Path(dataset_dir)
        for tid in expected_list:
            require_materialized_file(ds_dir / "videos" / f"{tid}.mp4", f"GT video {tid}")
            cap_file = ds_dir / "captions" / f"{tid}.json"
            require_materialized_file(cap_file, f"GT caption {tid}")
            json.loads(cap_file.read_text(encoding="utf-8"))
        if require_writable_gt:
            sam2_dir = ds_dir / "sam2_pkls"
            depth_dir = ds_dir / "depth_npzs"
            _probe_writable_dir(sam2_dir, "sam2_pkls")
            _probe_writable_dir(depth_dir, "depth_npzs")
            for tid in expected_list:
                _probe_writable_existing_target(sam2_dir / f"{tid}.pkl", f"sam2_pkls/{tid}.pkl")
                _probe_writable_existing_target(depth_dir / f"{tid}.npz", f"depth_npzs/{tid}.npz")

    return len(expected_list)


def ensure_safe_venv_target(venv_path: Path, label: str = "virtualenv") -> None:
    venv_path = Path(venv_path)
    if venv_path.is_symlink():
        raise RuntimeError(f"Refusing symlink {label} path: {venv_path}")
    if venv_path.exists() and not venv_path.is_dir():
        raise RuntimeError(f"{label} path {venv_path} exists and is not a directory.")
    if venv_path.is_dir() and any(venv_path.iterdir()) and not (venv_path / "pyvenv.cfg").is_file():
        raise RuntimeError(f"Refusing to wipe or overwrite non-virtualenv directory (missing pyvenv.cfg): {venv_path}")


def verify_zip_weight_file(path: Path, *, min_bytes: int = MIN_EVAL_WEIGHT_BYTES) -> None:
    """Validate PyTorch ZIP checkpoint size, archive structure (data.pkl + storage), and member CRCs."""
    require_materialized_file(path, path.name, min_bytes=min_bytes)
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"Checkpoint {path} is not a valid PyTorch zip archive.")
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise RuntimeError(f"Checkpoint {path} zip archive is empty.")
            info_by_name = {info.filename: info for info in infos}
            data_pkl_candidates = [name for name in info_by_name if name == "data.pkl" or name.endswith("/data.pkl")]
            if not data_pkl_candidates:
                raise RuntimeError(f"Checkpoint {path} is missing PyTorch data.pkl archive member.")
            valid_layout = False
            for pkl_name in data_pkl_candidates:
                if info_by_name[pkl_name].file_size <= 0:
                    continue
                prefix = pkl_name[: -len("data.pkl")]
                ver_name = f"{prefix}version"
                if ver_name not in info_by_name:
                    continue
                ver_text = zf.read(ver_name).decode("ascii", errors="strict").strip()
                if not ver_text.isdigit() or int(ver_text) <= 0:
                    continue
                data_prefix = f"{prefix}data/"
                has_storage = any(
                    name.startswith(data_prefix) and not name.endswith("/") and info.file_size > 0
                    for name, info in info_by_name.items()
                )
                if has_storage:
                    valid_layout = True
                    break
            if not valid_layout:
                raise RuntimeError(
                    f"Checkpoint {path} does not match PyTorch ZIP archive layout "
                    "(requires non-empty data.pkl, numeric version, and data/ tensor storage entries)."
                )
            bad_member = zf.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Checkpoint {path} failed ZIP CRC integrity check on member {bad_member!r}.")
    except (zipfile.BadZipFile, zlib.error, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(f"Checkpoint {path} has a corrupt zip payload: {exc}") from exc


def verify_safetensors_framing(
    path: Path,
    *,
    min_bytes: int = 16,
    eval_python: Path | None = None,
) -> None:
    """Validate safetensors metadata, dtype/shape sizes, contiguous offsets, exact framing, and safe_open."""
    require_materialized_file(path, path.name, min_bytes=min_bytes)
    file_size = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"Truncated safetensors header in {path}.")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or 8 + header_len > file_size:
            raise RuntimeError(f"Invalid safetensors header length {header_len} for file size {file_size} in {path}.")
        header = json.loads(fh.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise RuntimeError(f"Invalid safetensors JSON header in {path}.")
    if "__metadata__" in header:
        meta_block = header["__metadata__"]
        if not isinstance(meta_block, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in meta_block.items()
        ):
            raise RuntimeError(f"Invalid safetensors __metadata__ mapping in {path}: expected dict[str, str].")
    data_section_bytes = file_size - 8 - header_len
    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensor_entries:
        raise RuntimeError(f"Safetensors {path} contains zero tensor entries.")

    intervals: list[tuple[int, int, str]] = []
    for tname, meta in tensor_entries.items():
        if not isinstance(meta, dict):
            raise RuntimeError(f"Invalid tensor metadata for {tname!r} in {path}.")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _SAFETENSORS_DTYPE_BYTES:
            raise RuntimeError(f"Unsupported or invalid safetensors dtype {dtype!r} for {tname!r} in {path}.")
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
        ):
            raise RuntimeError(f"Invalid safetensors shape {shape!r} for {tname!r} in {path}.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_section_bytes
        ):
            raise RuntimeError(f"Invalid data_offsets {offsets!r} for tensor {tname!r} in {path}.")
        expected_nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        actual_nbytes = offsets[1] - offsets[0]
        if actual_nbytes != expected_nbytes:
            raise RuntimeError(
                f"Safetensors byte-length mismatch for {tname!r} in {path}: "
                f"offsets span {actual_nbytes} bytes, but dtype={dtype} shape={shape} requires {expected_nbytes} bytes."
            )
        intervals.append((offsets[0], offsets[1], tname))

    intervals.sort()
    cursor = 0
    for start, end, tname in intervals:
        if start < cursor:
            raise RuntimeError(f"Overlapping safetensors offsets at {tname!r} ({start} < {cursor}) in {path}.")
        if start > cursor:
            raise RuntimeError(f"Safetensors offset gap before {tname!r} (expected {cursor}, got {start}) in {path}.")
        cursor = end

    if 8 + header_len + cursor != file_size:
        raise RuntimeError(f"Safetensors framing mismatch in {path}: 8 + {header_len} + {cursor} != {file_size}.")

    # When official safetensors is installed in eval_python, validate with safe_open as well.
    if eval_python is not None and eval_python.is_file() and os.access(eval_python, os.X_OK):
        st_probe = subprocess.run(
            [
                str(eval_python),
                "-c",
                (
                    "import importlib.util, sys\n"
                    "if importlib.util.find_spec('safetensors') is None:\n"
                    "    sys.exit(0)\n"
                    "from safetensors import safe_open\n"
                    "with safe_open(sys.argv[1], framework='pt', device='cpu') as f:\n"
                    "    if not f.keys():\n"
                    "        raise RuntimeError('safetensors archive contains no tensors')\n"
                ),
                str(path),
            ],
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if st_probe.returncode != 0:
            raise RuntimeError(
                f"Official safetensors.safe_open rejected {path}: {st_probe.stderr.strip() or st_probe.stdout.strip()}"
            )


def _find_stray_partial_artifacts(root: Path) -> list[Path]:
    """Return stray .incomplete/.part/.tmp files outside HuggingFace's resumable .cache/ directories."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    for item in root.rglob("*"):
        if ".cache" in item.relative_to(root).parts:
            continue
        if item.is_file() and item.suffix in {".incomplete", ".part", ".tmp"}:
            found.append(item)
    return found


def _verify_gdino_dir(gdino_dir: Path, eval_python: Path) -> None:
    if not gdino_dir.is_dir():
        raise FileNotFoundError(f"Missing GroundingDINO directory: {gdino_dir}")
    stray = _find_stray_partial_artifacts(gdino_dir)
    if stray:
        raise RuntimeError(f"Incomplete evaluator checkpoint artifact detected: {stray[0]}")

    for cfg_name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"):
        cfg_file = gdino_dir / cfg_name
        require_materialized_file(cfg_file, f"GroundingDINO {cfg_name}")
        json.loads(cfg_file.read_text(encoding="utf-8"))
    has_tok_json = (gdino_dir / "tokenizer.json").is_file() and (gdino_dir / "tokenizer.json").stat().st_size > 0
    has_vocab = (gdino_dir / "vocab.txt").is_file() and (gdino_dir / "vocab.txt").stat().st_size > 0
    if not (has_tok_json or has_vocab):
        raise RuntimeError(f"GroundingDINO at {gdino_dir} requires non-empty tokenizer.json or vocab.txt.")
    if has_tok_json:
        require_materialized_file(gdino_dir / "tokenizer.json", "GroundingDINO tokenizer.json")
        json.loads((gdino_dir / "tokenizer.json").read_text(encoding="utf-8"))
    if has_vocab:
        require_materialized_file(gdino_dir / "vocab.txt", "GroundingDINO vocab.txt")

    st_file = gdino_dir / "model.safetensors"
    bin_file = gdino_dir / "pytorch_model.bin"
    if st_file.is_file():
        verify_safetensors_framing(st_file, eval_python=eval_python)
    elif bin_file.is_file():
        verify_zip_weight_file(bin_file)
    else:
        raise FileNotFoundError(
            f"GroundingDINO at {gdino_dir} is missing both model.safetensors and pytorch_model.bin."
        )

    proc_check = subprocess.run(
        [
            str(eval_python),
            "-c",
            "import sys; from transformers import AutoProcessor; "
            "AutoProcessor.from_pretrained(sys.argv[1], local_files_only=True)",
            str(gdino_dir),
        ],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_check.returncode != 0:
        raise RuntimeError(
            f"GroundingDINO local AutoProcessor load failed for {gdino_dir}: "
            f"{proc_check.stderr.strip() or proc_check.stdout.strip()}"
        )


def verify_evaluator_checkpoints(eval_root: Path, eval_python: Path) -> None:
    """Validate evaluator weights structurally without brittle hardcoded upstream byte sizes."""
    eval_root = Path(eval_root)
    ckpt_root = eval_root / "checkpoint"
    stray = _find_stray_partial_artifacts(ckpt_root)
    if stray:
        raise RuntimeError(f"Incomplete evaluator checkpoint artifact detected: {stray[0]}")

    for rel_path in EVAL_ZIP_WEIGHT_RELPATHS:
        verify_zip_weight_file(eval_root / rel_path)

    _verify_gdino_dir(ckpt_root / "IDEA-Research" / "grounding-dino-tiny", eval_python)


def _repair_evaluator_checkpoints_staged(eval_root: Path, eval_python: Path, eval_venv: Path) -> None:
    """Run get_checkpoint.sh in a staging directory and promote only validated repairs.

    Never overwrites already-healthy weights in place and preserves HuggingFace's
    resumable ``.cache/`` directory across retries.
    """
    # Clean stray non-.cache partial artifacts BEFORE classifying live weights so a stray .tmp
    # beside otherwise healthy weights does not trigger an unnecessary download.
    for stray in _find_stray_partial_artifacts(eval_root / "checkpoint"):
        stray.unlink(missing_ok=True)

    valid_zips: set[str] = set()
    for rel_path in EVAL_ZIP_WEIGHT_RELPATHS:
        try:
            verify_zip_weight_file(eval_root / rel_path)
            valid_zips.add(rel_path)
        except Exception:
            pass

    gdino_rel = Path("checkpoint") / "IDEA-Research" / "grounding-dino-tiny"
    live_gdino = eval_root / gdino_rel
    gdino_valid = False
    try:
        _verify_gdino_dir(live_gdino, eval_python)
        gdino_valid = True
    except Exception:
        pass

    if len(valid_zips) == len(EVAL_ZIP_WEIGHT_RELPATHS) and gdino_valid:
        return

    get_ckpt_script = eval_root / "get_checkpoint.sh"
    if not get_ckpt_script.is_file():
        raise FileNotFoundError(f"Evaluator checkpoint download script not found: {get_ckpt_script}")

    stage_dir = Path(tempfile.mkdtemp(prefix=".paibench_ckpt_stage_", dir=str(eval_root)))
    staged_gdino = stage_dir / gdino_rel
    live_hf_cache = live_gdino / ".cache"
    staged_hf_cache = staged_gdino / ".cache"
    promoted_gdino = False
    live_cache_staged = False
    downloader_ran = False
    cache_handled = False
    retain_stage_dir = False

    def _persist_staged_hf_cache() -> str | None:
        nonlocal cache_handled, retain_stage_dir
        if cache_handled:
            return None
        cache_handled = True
        if gdino_valid or promoted_gdino or not (live_cache_staged or downloader_ran):
            return None
        try:
            if not staged_hf_cache.is_dir() or staged_hf_cache.is_symlink():
                return None
        except OSError as exc:
            retain_stage_dir = True
            return f"retained staged HF cache at {staged_hf_cache} (cache inspection failed: {exc})"
        try:
            has_entries = any(staged_hf_cache.iterdir())
        except OSError as exc:
            retain_stage_dir = True
            return f"retained staged HF cache at {staged_hf_cache} (could not inspect cache contents: {exc})"
        if not has_entries:
            return None
        try:
            if live_gdino.is_symlink() or (live_gdino.exists() and not live_gdino.is_dir()):
                retain_stage_dir = True
                return f"retained staged HF cache at {staged_hf_cache} (cannot move into non-directory {live_gdino})"
            live_gdino.mkdir(parents=True, exist_ok=True)
            if live_hf_cache.is_symlink():
                live_hf_cache.unlink()
            elif live_hf_cache.is_dir():
                if any(live_hf_cache.iterdir()):
                    retain_stage_dir = True
                    return (
                        f"retained staged HF cache at {staged_hf_cache} "
                        f"(existing non-empty live cache at {live_hf_cache} was left untouched)"
                    )
                live_hf_cache.rmdir()
            elif live_hf_cache.exists():
                retain_stage_dir = True
                return f"retained staged HF cache at {staged_hf_cache} (cannot replace non-directory {live_hf_cache})"
            try:
                os.rename(staged_hf_cache, live_hf_cache)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                tmp_live_cache = live_gdino / f".cache.tmp_{os.getpid()}"
                shutil.rmtree(tmp_live_cache, ignore_errors=True)
                try:
                    shutil.copytree(staged_hf_cache, tmp_live_cache)
                    os.rename(tmp_live_cache, live_hf_cache)
                except OSError:
                    shutil.rmtree(tmp_live_cache, ignore_errors=True)
                    raise
            return None
        except OSError as exc:
            retain_stage_dir = True
            return f"retained staged HF cache at {staged_hf_cache} (move to {live_hf_cache} failed: {exc})"

    try:
        if (
            not gdino_valid
            and not live_gdino.is_symlink()
            and live_hf_cache.is_dir()
            and not live_hf_cache.is_symlink()
        ):
            staged_gdino.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(live_hf_cache, staged_hf_cache)
                live_cache_staged = True
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise

        dl_env = _clean_subprocess_env(
            {
                "PATH": f"{eval_venv / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            }
        )
        downloader_ran = True
        dl_proc = subprocess.run(
            ["bash", str(get_ckpt_script)],
            cwd=str(stage_dir),
            env=dl_env,
            capture_output=True,
            check=False,
        )

        # Validate every artifact required for this repair BEFORE promoting anything into eval_root.
        # Even if get_checkpoint.sh exited non-zero on an already-healthy artifact (e.g. a cached
        # GroundingDINO download failing while the needed PyTorch weights succeeded), promote the
        # repair iff all required artifacts pass validation.
        missing_zips = [rel for rel in EVAL_ZIP_WEIGHT_RELPATHS if rel not in valid_zips]
        validation_errors: list[tuple[str, Exception]] = []
        for rel_path in missing_zips:
            try:
                verify_zip_weight_file(stage_dir / rel_path)
            except Exception as exc:
                validation_errors.append((rel_path, exc))
        if not gdino_valid:
            try:
                _verify_gdino_dir(staged_gdino, eval_python)
            except Exception as exc:
                validation_errors.append((str(gdino_rel), exc))

        if validation_errors:
            first_label, first_exc = validation_errors[0]
            stderr_raw = (dl_proc.stderr or b"").decode("utf-8", errors="replace")
            stdout_raw = (dl_proc.stdout or b"").decode("utf-8", errors="replace")
            stderr_text = stderr_raw.strip()
            stdout_text = stdout_raw.strip()
            log_path: Path | None = None
            if stderr_text or stdout_text:
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        prefix=".paibench_get_checkpoint_failed_",
                        suffix=".log",
                        dir=str(eval_root),
                        delete=False,
                    ) as log_fh:
                        log_fh.write(f"exit_status: {dl_proc.returncode}\n")
                        log_fh.write("--- STDOUT ---\n")
                        log_fh.write(stdout_raw)
                        if stdout_raw and not stdout_raw.endswith("\n"):
                            log_fh.write("\n")
                        log_fh.write("--- STDERR ---\n")
                        log_fh.write(stderr_raw)
                        if stderr_raw and not stderr_raw.endswith("\n"):
                            log_fh.write("\n")
                        log_path = Path(log_fh.name)
                except OSError:
                    log_path = None
            output_parts: list[str] = []
            if stderr_text:
                if len(stderr_text) > 1500:
                    stderr_text = f"{stderr_text[:750]}\n...[truncated]...\n{stderr_text[-750:]}"
                output_parts.append(f"stderr: {stderr_text}")
            if stdout_text:
                if len(stdout_text) > 1500:
                    stdout_text = f"{stdout_text[:750]}\n...[truncated]...\n{stdout_text[-750:]}"
                output_parts.append(f"stdout: {stdout_text}")
            if log_path is not None:
                output_parts.append(f"full log: {log_path}")
            cache_note = _persist_staged_hf_cache()
            if cache_note:
                output_parts.append(cache_note)
            detail_suffix = f"; {'; '.join(output_parts)}" if output_parts else ""
            summary = "; ".join(f"{lbl}: {err}" for lbl, err in validation_errors)
            raise RuntimeError(
                f"Evaluator checkpoint repair failed (get_checkpoint.sh exited with status "
                f"{dl_proc.returncode}{detail_suffix}). Required artifacts failed validation: {summary}"
            ) from first_exc

        if dl_proc.returncode != 0:
            print(
                f"Note: get_checkpoint.sh exited with status {dl_proc.returncode}, "
                f"but all {len(missing_zips) + (0 if gdino_valid else 1)} required repair artifact(s) "
                "passed validation and will be promoted."
            )

        # Atomically promote only the missing/repaired weights with full independent rollback on any
        # promotion error; already-healthy live weights remain completely untouched.
        promoted_zips: list[tuple[Path, Path | None, bool]] = []
        backup_gdino: Path | None = None
        try:
            for rel_path in missing_zips:
                dst = eval_root / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                backup_zip: Path | None = None
                if dst.exists() or dst.is_symlink():
                    backup_zip = dst.parent / f".{dst.name}.old_{os.getpid()}"
                    if backup_zip.is_symlink() or backup_zip.is_file():
                        backup_zip.unlink()
                    elif backup_zip.is_dir():
                        shutil.rmtree(backup_zip)
                    os.replace(dst, backup_zip)
                    promoted_zips.append((dst, backup_zip, False))
                os.replace(stage_dir / rel_path, dst)
                if backup_zip is not None:
                    promoted_zips[-1] = (dst, backup_zip, True)
                else:
                    promoted_zips.append((dst, None, True))

            if not gdino_valid:
                live_gdino.parent.mkdir(parents=True, exist_ok=True)
                if live_gdino.exists() or live_gdino.is_symlink():
                    backup_gdino = live_gdino.parent / f".{live_gdino.name}.old_{os.getpid()}"
                    if backup_gdino.is_symlink() or backup_gdino.is_file():
                        backup_gdino.unlink()
                    elif backup_gdino.is_dir():
                        shutil.rmtree(backup_gdino)
                    os.replace(live_gdino, backup_gdino)
                os.replace(staged_gdino, live_gdino)
                promoted_gdino = True
        except Exception as promote_exc:
            rollback_errors: list[str] = []
            if promoted_gdino or backup_gdino is not None:
                try:
                    if promoted_gdino and (live_gdino.exists() or live_gdino.is_symlink()):
                        if live_gdino.is_symlink() or live_gdino.is_file():
                            live_gdino.unlink(missing_ok=True)
                        else:
                            shutil.rmtree(live_gdino)
                        promoted_gdino = False
                    if backup_gdino is not None and (backup_gdino.exists() or backup_gdino.is_symlink()):
                        if not live_gdino.exists() and not live_gdino.is_symlink():
                            os.replace(backup_gdino, live_gdino)
                except Exception as rb_exc:
                    rollback_errors.append(f"{live_gdino}: {rb_exc}")

            for dst, backup_zip, dst_promoted in reversed(promoted_zips):
                try:
                    if dst_promoted:
                        if dst.is_symlink() or dst.is_file():
                            dst.unlink(missing_ok=True)
                        elif dst.is_dir():
                            shutil.rmtree(dst)
                    if backup_zip is not None and (backup_zip.exists() or backup_zip.is_symlink()):
                        if not dst.exists() and not dst.is_symlink():
                            os.replace(backup_zip, dst)
                except Exception as rb_exc:
                    rollback_errors.append(f"{dst}: {rb_exc}")

            if rollback_errors:
                cache_note = _persist_staged_hf_cache()
                cache_suffix = f"; {cache_note}" if cache_note else ""
                raise RuntimeError(
                    f"Evaluator checkpoint promotion failed ({promote_exc}); "
                    f"rollback also failed: {'; '.join(rollback_errors)}{cache_suffix}"
                ) from promote_exc
            raise

        # All promotions succeeded; discard backups.
        for _, backup_zip, _ in promoted_zips:
            if backup_zip is not None:
                if backup_zip.is_symlink() or backup_zip.is_file():
                    backup_zip.unlink(missing_ok=True)
                elif backup_zip.is_dir():
                    shutil.rmtree(backup_zip, ignore_errors=True)
        if backup_gdino is not None:
            if backup_gdino.is_symlink() or backup_gdino.is_file():
                backup_gdino.unlink(missing_ok=True)
            elif backup_gdino.is_dir():
                shutil.rmtree(backup_gdino, ignore_errors=True)
    finally:
        cache_note = _persist_staged_hf_cache()
        if cache_note:
            print(f"Warning: {cache_note}", file=sys.stderr)
        if not retain_stage_dir:
            shutil.rmtree(stage_dir, ignore_errors=True)


def ensure_paibench_evaluator(
    *,
    eval_root: Path | None = None,
    eval_venv: Path | None = None,
    allow_download: bool = True,
) -> tuple[Path, Path]:
    initial_cwd = _initial_cwd_physical()
    ev_root = _resolve_parent_preserving_leaf(
        eval_root if eval_root is not None else _ACTIVE_CONFIG["PAIBENCH_EVAL_ROOT"],
        initial_cwd,
        "PAIBENCH_EVAL_ROOT",
    )
    ev_venv = _resolve_parent_preserving_leaf(
        eval_venv if eval_venv is not None else _ACTIVE_CONFIG["PAIBENCH_UV_ENV"],
        initial_cwd,
        "PAIBENCH_UV_ENV",
    )
    eff_cosmos3_venv = _resolve_parent_preserving_leaf(
        os.environ.get("COSMOS3_UV_ENV", str(_ACTIVE_CONFIG["COSMOS3_UV_ENV"])),
        initial_cwd,
        "COSMOS3_UV_ENV",
    )
    prot_dirs = [
        *protected_venv_dirs(),
        ev_root,
        _canonical_protected_path(ev_root, initial_cwd, "PAIBENCH_EVAL_ROOT"),
    ]
    validate_venv_paths(eff_cosmos3_venv, ev_venv, prot_dirs)
    ensure_safe_venv_target(ev_venv, "PAIBENCH_UV_ENV")

    repo_dir = ev_root.parent
    git_url = _env_nonempty("PAIBENCH_EVAL_GIT_URL") or "https://github.com/SHI-Labs/physical-ai-bench.git"
    git_branch = _env_nonempty("PAIBENCH_EVAL_GIT_BRANCH") or "main"
    git_commit = (
        os.environ["PAIBENCH_EVAL_GIT_COMMIT"]
        if "PAIBENCH_EVAL_GIT_COMMIT" in os.environ
        else "2f3b687410029b98397fbc51fa4de36bfd45627d"
    )
    patch_file = (
        os.environ["PAIBENCH_EVAL_PATCH"]
        if "PAIBENCH_EVAL_PATCH" in os.environ
        else str(Path(_ACTIVE_CONFIG["PATCHES_DIR"]) / "physical-ai-bench-metric-alignment.patch")
    )
    auto_marker = repo_dir / ".git" / "paibench-auto-created"

    def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "-c", "credential.helper=", *args],
            capture_output=True,
            text=True,
            env=_clean_subprocess_env({"GIT_TERMINAL_PROMPT": "0"}),
            check=False,
        )
        if check and res.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed in {repo_dir}: {res.stderr.strip()}")
        return res

    if not ev_root.exists():
        if not allow_download:
            raise FileNotFoundError(f"PAIBENCH_EVAL_ROOT={ev_root} does not exist and allow_download=False.")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "-c", "credential.helper=", "clone", "-b", git_branch, "--", git_url, str(repo_dir)],
            check=True,
            env=_clean_subprocess_env({"GIT_TERMINAL_PROMPT": "0"}),
        )
        auto_marker.touch()
        _git("submodule", "update", "--init", "--recursive")

    if git_commit and auto_marker.exists():
        want = _git("rev-parse", "--verify", "--quiet", f"{git_commit}^{{commit}}", check=False).stdout.strip()
        if not want:
            _git("fetch", "--quiet", "origin", git_commit)
            want = _git("rev-parse", "--verify", f"{git_commit}^{{commit}}").stdout.strip()
        if _git("rev-parse", "HEAD").stdout.strip() != want:
            if (
                patch_file
                and os.path.isfile(patch_file)
                and _git("apply", "--reverse", "--check", patch_file, check=False).returncode == 0
            ):
                _git("apply", "--reverse", patch_file)
            if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
                raise RuntimeError(
                    f"{repo_dir} is not at {git_commit} and has local changes; clean it or set PAIBENCH_EVAL_ROOT."
                )
            _git("checkout", "--quiet", "--detach", want)
            _git("submodule", "update", "--init", "--recursive")

    if patch_file:
        if not os.path.isfile(patch_file):
            raise FileNotFoundError(f"Missing eval library patch: {patch_file}")
        if _git("apply", "--reverse", "--check", patch_file, check=False).returncode == 0:
            pass
        elif _git("apply", "--check", patch_file, check=False).returncode == 0:
            _git("apply", patch_file)
        else:
            raise RuntimeError(f"Eval library patch {patch_file} does not apply cleanly to {repo_dir}.")

    eval_python = ev_venv / "bin" / "python"
    eval_torchrun = ev_venv / "bin" / "torchrun"

    def _eval_venv_healthy() -> bool:
        if not (
            eval_python.is_file()
            and os.access(eval_python, os.X_OK)
            and eval_torchrun.is_file()
            and os.access(eval_torchrun, os.X_OK)
        ):
            return False
        chk = subprocess.run(
            [
                str(eval_python),
                "-c",
                "import importlib.metadata as m, torch, torchvision, sam2, transformers, cv2, hydra, lpips, decord, huggingface_hub; "
                "assert m.version('sam2') == '1.1.0', m.version('sam2'); "
                "assert m.version('transformers') == '4.46.3', m.version('transformers')",
            ],
            cwd=str(ev_root),
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        return chk.returncode == 0

    force_install = os.environ.get("FORCE_INSTALL") == "1"
    skip_install = os.environ.get("SKIP_INSTALL") == "1"
    if force_install or (not skip_install and not _eval_venv_healthy()):
        validate_venv_paths(eff_cosmos3_venv, ev_venv, prot_dirs)
        ensure_safe_venv_target(ev_venv, "PAIBENCH_UV_ENV")
        if force_install and ev_venv.is_dir():
            shutil.rmtree(ev_venv)
        ev_venv.parent.mkdir(parents=True, exist_ok=True)
        uv_env = _clean_subprocess_env(
            {
                "UV_PROJECT_ENVIRONMENT": str(ev_venv),
                "UV_HTTP_TIMEOUT": os.environ.get("UV_HTTP_TIMEOUT", "300"),
                "UV_EXTRA_INDEX_URL": os.environ.get("UV_EXTRA_INDEX_URL", "https://pypi.org/simple"),
            }
        )
        subprocess.run(["uv", "sync", "--directory", str(ev_root)], check=True, env=uv_env)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(eval_python),
                "sam2==1.1.0",
                "transformers==4.46.3",
                "huggingface_hub",
            ],
            check=True,
            env=uv_env,
        )
        if (
            subprocess.run(
                [str(eval_python), "-c", "import cv2"],
                env=_clean_subprocess_env(),
                capture_output=True,
                check=False,
            ).returncode
            != 0
        ):
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(eval_python),
                    "opencv-python-headless",
                    "opencv-contrib-python-headless",
                ],
                check=True,
                env=uv_env,
            )
    if not _eval_venv_healthy():
        raise RuntimeError(
            f"PAIBENCH_UV_ENV={ev_venv} is unhealthy (requires executable torchrun and "
            "torch, torchvision, cv2, hydra, lpips, decord, huggingface_hub, sam2==1.1.0, transformers==4.46.3)."
        )

    try:
        verify_evaluator_checkpoints(ev_root, eval_python)
    except Exception:
        if not allow_download:
            raise
        _repair_evaluator_checkpoints_staged(ev_root, eval_python, ev_venv)
        verify_evaluator_checkpoints(ev_root, eval_python)

    return ev_root, ev_venv


def prepare_worker_chunks(
    manifest_path: Path,
    raw_dir: Path,
    modality_dir: Path,
    num_gpus: int,
    *,
    max_tasks_per_worker: int | None = None,
) -> tuple[dict[int, list[Path]], int]:
    cap = int(max_tasks_per_worker if max_tasks_per_worker is not None else _ACTIVE_CONFIG["MAX_TASKS_PER_WORKER"])
    if not (1 <= cap <= 150):
        raise ValueError(f"max_tasks_per_worker={cap} out of bounds; expected 1 <= cap <= 150.")
    if num_gpus < 1:
        raise ValueError(f"num_gpus={num_gpus} must be >= 1.")

    modality_dir = Path(modality_dir)
    raw_dir = Path(raw_dir)
    videos_dir = modality_dir / "videos"
    for stale in modality_dir.glob("shard_*.jsonl"):
        stale.unlink(missing_ok=True)

    all_rows = [
        json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    gpu_queues: dict[int, list[Path]] = {gi: [] for gi in range(num_gpus)}
    skipped_existing = 0

    for gi in range(num_gpus):
        shard_rows = [row for idx, row in enumerate(all_rows) if idx % num_gpus == gi]
        pending_rows: list[dict] = []
        for row in shard_rows:
            tid = row["name"]
            raw_mp4 = raw_dir / tid / "vision.mp4"
            flat_mp4 = videos_dir / f"{tid}.mp4"
            raw_valid = (
                raw_mp4.is_file()
                and not raw_mp4.is_symlink()
                and not is_lfs_pointer(raw_mp4)
                and raw_mp4.stat().st_size >= MIN_VALID_VIDEO_BYTES
            )
            if raw_valid:
                skipped_existing += 1
                continue
            # Purge undersized/corrupt raw stubs and stale flat copies before retry
            if os.path.lexists(raw_mp4):
                raw_mp4.unlink(missing_ok=True)
            if os.path.lexists(flat_mp4):
                flat_mp4.unlink(missing_ok=True)
            pending_rows.append(row)

        for ci, start in enumerate(range(0, len(pending_rows), cap)):
            batch = pending_rows[start : start + cap]
            cpath = modality_dir / f"shard_{gi}_chunk_{ci:02d}.jsonl"
            cpath.write_text("".join(json.dumps(r) + "\n" for r in batch), encoding="utf-8")
            gpu_queues[gi].append(cpath)

    return gpu_queues, skipped_existing


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_sharded_modality_workers(
    modality: str,
    *,
    cosmos3_repo: Path | None = None,
    cosmos3_venv: Path | None = None,
    checkpoint: str | None = None,
    gpu_tokens_override: list[str] | None = None,
) -> dict[str, int | str]:
    mod_upper = modality.upper()
    state = os.environ.get(f"{mod_upper}_FULL_STATE", "invalid")
    if state == "disabled":
        print(f"RUN_ALL_{mod_upper} is False — skipping {modality} full sweep.")
        return {"status": "disabled", "completed_chunks": 0, "skipped_existing": 0}
    if state != "ready":
        raise RuntimeError(
            f"{mod_upper}_FULL_STATE={state!r} (expected 'ready'). Run the {modality} setup cell cleanly first."
        )
    active_epoch = os.environ.get("CONFIG_EPOCH_ID", str(_ACTIVE_CONFIG.get("CONFIG_EPOCH_ID", "")))
    if os.environ.get(f"{mod_upper}_HANDOFF_EPOCH") != active_epoch:
        raise RuntimeError(
            f"Stale {mod_upper}_HANDOFF_EPOCH detected (config changed since setup); re-run the {modality} setup cell."
        )
    assert_no_upstream_failures()

    repo_dir = (
        Path(cosmos3_repo)
        if cosmos3_repo is not None
        else Path(os.environ.get("COSMOS3_REPO", str(_ACTIVE_CONFIG["COSMOS3_REPO"])))
    )
    venv_dir = (
        Path(cosmos3_venv)
        if cosmos3_venv is not None
        else Path(os.environ.get("COSMOS3_UV_ENV", str(_ACTIVE_CONFIG["COSMOS3_UV_ENV"])))
    )
    handoff_ckpt = os.environ.get(f"{mod_upper}_HANDOFF_CHECKPOINT")
    if not handoff_ckpt:
        raise RuntimeError(f"Missing {mod_upper}_HANDOFF_CHECKPOINT; re-run the {modality} setup cell.")
    if checkpoint is not None and checkpoint != handoff_ckpt:
        raise RuntimeError(
            f"Explicit checkpoint={checkpoint!r} conflicts with {mod_upper}_HANDOFF_CHECKPOINT={handoff_ckpt!r}; "
            f"re-run Section 1 and the {modality} setup cell."
        )
    cfg_ckpt = str(_ACTIVE_CONFIG.get("CHECKPOINT", handoff_ckpt))
    live_ckpt = os.environ.get("PAIBENCH_C_CHECKPOINT", cfg_ckpt)
    if live_ckpt != handoff_ckpt or cfg_ckpt != handoff_ckpt:
        raise RuntimeError(
            f"Checkpoint changed after {modality} setup (handoff={handoff_ckpt!r}, "
            f"live={live_ckpt!r}, config={cfg_ckpt!r}); re-run Section 1 and the {modality} setup cell."
        )
    manifest_path = Path(os.environ[f"{mod_upper}_FULL_INPUT"])
    raw_dir = Path(os.environ[f"{mod_upper}_FULL_OUTPUT_DIR"])
    modality_dir = Path(os.environ[f"{mod_upper}_FULL_MODALITY_DIR"])
    ckpt_root = modality_dir.parent

    def _is_valid_existing_mp4(path: Path) -> bool:
        try:
            st = path.stat()
        except FileNotFoundError:
            return False
        return stat.S_ISREG(st.st_mode) and st.st_size >= MIN_VALID_VIDEO_BYTES

    def _has_existing_sweep_outputs() -> bool:
        if raw_dir.is_dir() and any(_is_valid_existing_mp4(p) for p in raw_dir.glob("*/vision.mp4")):
            return True
        for mod_name in ("edge", "blur", "depth", "seg"):
            mod_root = ckpt_root / mod_name
            for pattern in ("outputs/*/vision.mp4", "raw/*/vision.mp4", "videos/*.mp4"):
                if mod_root.is_dir() and any(_is_valid_existing_mp4(p) for p in mod_root.glob(pattern)):
                    return True
        return False

    ckpt = materialize_inference_checkpoint(
        handoff_ckpt,
        cosmos3_venv=venv_dir,
        revision_pin_file=ckpt_root / ".hf_checkpoint_revision.json",
        has_existing_outputs=_has_existing_sweep_outputs(),
    )

    gpu_tokens = (
        list(gpu_tokens_override)
        if gpu_tokens_override is not None
        else resolve_gpu_selection(python_exe=venv_dir / "bin" / "python", verify_runtime=True)
    )
    if not gpu_tokens:
        raise RuntimeError("No GPUs available for sharded modality workers.")

    logs_dir = modality_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    gpu_queues, skipped_existing = prepare_worker_chunks(
        manifest_path,
        raw_dir,
        modality_dir,
        len(gpu_tokens),
        max_tasks_per_worker=int(
            os.environ.get("PAIBENCH_C_MAX_TASKS_PER_WORKER", str(_ACTIVE_CONFIG["MAX_TASKS_PER_WORKER"]))
        ),
    )
    if not any(gpu_queues.values()):
        print(f"All {skipped_existing} {modality} task(s) already materialized under {raw_dir}.")
        return {"status": "complete", "completed_chunks": 0, "skipped_existing": skipped_existing}

    grace_sec = float(os.environ.get("PAIBENCH_C_WORKER_TERM_GRACE_SEC", "5.0"))
    pause_ms = float(os.environ.get("_PAIBENCH_C_TEST_REGISTER_PAUSE_MS", "0") or "0")

    interrupted_signum: int | None = None

    def _on_signal(signum: int, _frame: object) -> None:
        nonlocal interrupted_signum
        if interrupted_signum is None:
            interrupted_signum = signum

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    # active_procs maps slot_idx -> (Popen, gpu_token, chunk_path, log_fh)
    active_procs: dict[int, tuple[subprocess.Popen, str, Path, Any]] = {}
    all_pgids: set[int] = set()
    failed_slots: set[int] = set()
    failures: list[tuple[str, int, str, int]] = []
    completed_chunks = 0
    torch_home = str(_ACTIVE_CONFIG["TORCH_HOME"])

    def _has_admittable_chunks() -> bool:
        return any(bool(q) for slot, q in gpu_queues.items() if slot not in failed_slots)

    try:
        while active_procs or (not failures and _has_admittable_chunks()):
            if interrupted_signum is not None:
                break

            if not failures and interrupted_signum is None:
                for slot_idx, gpu_tok in enumerate(gpu_tokens):
                    if slot_idx in active_procs or slot_idx in failed_slots:
                        continue
                    if not gpu_queues[slot_idx]:
                        continue
                    if interrupted_signum is not None:
                        break
                    chunk_path = gpu_queues[slot_idx].pop(0)
                    log_path = logs_dir / f"{chunk_path.stem}.log"
                    log_fh = log_path.open("w", encoding="utf-8")
                    worker_env = _clean_subprocess_env(
                        {
                            "CUDA_VISIBLE_DEVICES": gpu_tok,
                            "PYTHONUNBUFFERED": "1",
                            "TORCH_HOME": torch_home,
                        }
                    )
                    cmd = [
                        str(venv_dir / "bin" / "python"),
                        "-m",
                        "cosmos_framework.scripts.inference",
                        "--parallelism-preset=latency",
                        "--no-guardrails",
                        "-i",
                        str(chunk_path),
                        "-o",
                        str(raw_dir),
                        "--checkpoint-path",
                        ckpt,
                    ]
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=str(repo_dir),
                            env=worker_env,
                            stdout=log_fh,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                            restore_signals=True,
                        )
                    except Exception:
                        log_fh.close()
                        raise
                    if pause_ms > 0:
                        time.sleep(pause_ms / 1000.0)
                    active_procs[slot_idx] = (proc, gpu_tok, chunk_path, log_fh)
                    all_pgids.add(proc.pid)

            if interrupted_signum is not None:
                break

            finished_slots: list[int] = []
            for slot_idx, (proc, gpu_tok, chunk_path, log_fh) in list(active_procs.items()):
                rc = proc.poll()
                if rc is not None:
                    log_fh.close()
                    finished_slots.append(slot_idx)
                    if rc == 0:
                        completed_chunks += 1
                        chunk_path.unlink(missing_ok=True)
                    else:
                        failed_slots.add(slot_idx)
                        failures.append((gpu_tok, proc.pid, chunk_path.name, rc))
            for slot_idx in finished_slots:
                active_procs.pop(slot_idx, None)

            if active_procs and interrupted_signum is None:
                time.sleep(0.02)

        if interrupted_signum is not None:
            target_pgids = {proc.pid for (proc, _g, _c, _f) in active_procs.values()} | {
                pg for pg in all_pgids if _pgid_alive(pg)
            }
            for pgid in target_pgids:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

            deadline = time.monotonic() + max(0.0, grace_sec)
            while time.monotonic() < deadline:
                still_alive = any(proc.poll() is None for (proc, _g, _c, _f) in active_procs.values()) or any(
                    _pgid_alive(pg) for pg in target_pgids
                )
                if not still_alive:
                    break
                time.sleep(0.01)

            for pgid in target_pgids:
                if _pgid_alive(pgid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            for _slot, (proc, _gpu_tok, _chunk_path, log_fh) in list(active_procs.items()):
                try:
                    proc.wait()
                finally:
                    log_fh.close()
            active_procs.clear()

            if interrupted_signum == signal.SIGINT:
                raise KeyboardInterrupt(
                    f"{modality} worker sweep interrupted by SIGINT; all worker process groups reaped."
                )
            raise RuntimeError(
                f"{modality} worker sweep terminated by signal {interrupted_signum}; all worker process groups reaped."
            )
    finally:
        for _slot, (proc, _gpu_tok, _chunk_path, log_fh) in list(active_procs.items()):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            log_fh.close()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if failures:
        first_rc = failures[0][3]
        details = ", ".join(f"gpu={gtok} pid={pid} chunk={cname} exit={rc}" for gtok, pid, cname, rc in failures)
        raise RuntimeError(
            f"{modality} generation failed in {len(failures)} worker(s) (first_exit={first_rc}; {details}); "
            f"see logs under {logs_dir}."
        )

    return {
        "status": "complete",
        "completed_chunks": completed_chunks,
        "skipped_existing": skipped_existing,
    }


def run_modality_evaluation(
    modality_dir: Path,
    metrics_out: Path,
    expected_task_ids: list[str],
    *,
    dataset_root: Path | None = None,
    eval_root: Path | None = None,
    eval_venv: Path | None = None,
    require_manifest: bool = False,
) -> dict:
    ds_root = Path(dataset_root) if dataset_root is not None else Path(_ACTIVE_CONFIG["PAIBENCH_C_DATASET_ROOT"])
    ev_root, ev_venv = ensure_paibench_evaluator(eval_root=eval_root, eval_venv=eval_venv)
    modality_dir = Path(modality_dir)
    raw_dir = modality_dir / "raw"
    videos_dir = modality_dir / "videos"
    if raw_dir.is_dir():
        collect_outputs(raw_dir, videos_dir, expected_task_ids=expected_task_ids)

    nvideos = validate_video_coverage(
        modality_dir,
        expected_task_ids,
        dataset_dir=ds_root,
        require_manifest=require_manifest,
        require_writable_gt=True,
    )
    eval_gpus = resolve_gpu_selection(python_exe=ev_venv / "bin" / "python", verify_runtime=True)
    nproc = min(nvideos, len(eval_gpus))
    eval_cvd = ",".join(eval_gpus[:nproc])

    metrics_out = Path(metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    eval_env = _clean_subprocess_env(
        {
            "CUDA_VISIBLE_DEVICES": eval_cvd,
            "PYTHONUNBUFFERED": "1",
            "TORCH_HOME": str(_ACTIVE_CONFIG["TORCH_HOME"]),
        }
    )

    subprocess.run(
        [
            str(ev_venv / "bin" / "torchrun"),
            "--standalone",
            f"--nproc_per_node={nproc}",
            "compute_metrics.py",
            "calculate-metrics",
            "--gt_path",
            str(ds_root),
            "--videos_path",
            str(modality_dir),
            "--output_path",
            str(metrics_out),
            "--force_recompute_gt_seg",
            "--force_recompute_gt_depth",
        ],
        cwd=str(ev_root),
        env=eval_env,
        check=True,
    )
    data = json.loads(metrics_out.read_text(encoding="utf-8"))
    return data.get("global", data) if isinstance(data, dict) else data


def run_standalone_full_evaluation(modalities: Sequence[str] = ALL_MODALITIES) -> dict[str, dict]:
    all_ids = sorted(load_tasks_by_id().keys())
    ckpt_slug = str(_ACTIVE_CONFIG["CHECKPOINT_SLUG"])
    ckpt_out_dir = Path(_ACTIVE_CONFIG["PAIBENCH_C_OUTPUT_ROOT"]) / ckpt_slug
    results: dict[str, dict] = {}
    for mod in modalities:
        mod_dir = ckpt_out_dir / mod
        metrics_file = ckpt_out_dir / f"{mod}_metrics.json"
        print(f"=== Evaluating {ckpt_slug}/{mod} ({len(all_ids)} tasks) ===")
        summary = run_modality_evaluation(
            mod_dir,
            metrics_file,
            all_ids,
            dataset_root=Path(_ACTIVE_CONFIG["PAIBENCH_C_DATASET_ROOT"]),
        )
        results[mod] = summary
        print(f"[{mod}] global metrics -> {json.dumps(summary, indent=2)}")
    return results


def validate_demo_eval_gate() -> None:
    """Validate canonical repo/dataset targets, upstream failure markers, and demo video provenance."""
    cache = Path(os.environ["COSMOS3_CACHE_ROOT"])
    for label, env_key, canon_key, cached_key, prefix in (
        ("COSMOS3_REPO", "COSMOS3_REPO", "COSMOS3_REPO_CANON", "CHECKOUT_FAILED_MARKER", "checkout_failed"),
        (
            "PAIBENCH_C_DATASET_ROOT",
            "DEMO_GT",
            "PAIBENCH_C_DATASET_ROOT_CANON",
            "DATASET_FAILED_MARKER",
            "dataset_download_failed",
        ),
    ):
        live = str(_canonical_protected_path(os.environ[env_key], label=label))
        expected_canon = os.environ.get(canon_key, "")
        if expected_canon and live != expected_canon:
            raise SystemExit(
                f"ERROR: {label} physical target changed after setup ({expected_canon} -> {live}); "
                "re-run Section 1 and setup cells."
            )
        live_marker = cache / f"{prefix}_{hashlib.sha256(live.encode('utf-8')).hexdigest()[:12]}"
        cached_marker = Path(os.environ[cached_key]) if os.environ.get(cached_key) else None
        for marker in (live_marker, cached_marker):
            if marker is not None and marker.exists():
                raise SystemExit(f"ERROR: Upstream failure marker active ({marker}); fix Sections 2/5 first.")

    validate_video_coverage(
        Path(os.environ["DEMO_VIDEOS_DIR"]),
        os.environ["DEMO_TASK_IDS_SPACE"].split(),
        dataset_dir=Path(os.environ["DEMO_GT"]),
        require_manifest=True,
        require_writable_gt=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PAI-Bench-C standalone helper CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prompts_parser = subparsers.add_parser("export-prompts", help="Write each task's prompt.json without GPU setup.")
    prompts_parser.add_argument("output_dir", type=Path, help="New directory for the per-task prompt files.")

    eval_parser = subparsers.add_parser("evaluate", help="Run full 600-task evaluation across modalities.")
    eval_parser.add_argument(
        "--modalities",
        nargs="+",
        choices=ALL_MODALITIES,
        default=list(ALL_MODALITIES),
        help="Modalities to evaluate (default: edge blur depth seg).",
    )

    subparsers.add_parser("validate-demo-eval", help="Validate demo evaluation provenance and upstream markers.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "export-prompts":
        try:
            export_prompts(args.output_dir)
        except FileExistsError:
            parser.error(f"{args.output_dir} already exists. Choose a new directory to preserve existing files.")
        return 0
    if args.command == "evaluate":
        configure_environment(cli_root=Path(__file__).resolve().parent)
        run_standalone_full_evaluation(modalities=args.modalities)
        return 0
    if args.command == "validate-demo-eval":
        validate_demo_eval_gate()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
