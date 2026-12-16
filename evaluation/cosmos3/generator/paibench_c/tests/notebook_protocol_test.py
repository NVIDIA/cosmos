# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Self-contained CPU protocol and regression tests for run_with_cosmos_framework.ipynb."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import nbformat
import pytest

PAIBENCH_C_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PAIBENCH_C_DIR / "run_with_cosmos_framework.ipynb"
LAUNCHER_PATH = PAIBENCH_C_DIR / "run_paibench_c.sh"
TASKS_JSON_PATH = PAIBENCH_C_DIR / "assets" / "tasks.json"
SPECS_DIR_PATH = PAIBENCH_C_DIR / "specs"
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 12345\n"


def _read_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_source(nb: dict, idx: int) -> str:
    return "".join(nb["cells"][idx]["source"])


def _write_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_fake_framework_checkout(root: Path) -> Path:
    (root / "cosmos_framework").mkdir(parents=True, exist_ok=True)
    (root / "cosmos_framework" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pyproject.toml").write_text('[project]\nname = "cosmos-framework"\n', encoding="utf-8")
    return root


def _make_fake_dataset(
    ds_root: Path,
    task_ids: list[str],
    *,
    mode: str | None = "demo",
) -> None:
    for sub in ("videos", "canny", "blur", "depth_vids", "sam2_vids"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)
        for tid in task_ids:
            (ds_root / sub / f"{tid}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"v" * 256)
    (ds_root / "captions").mkdir(parents=True, exist_ok=True)
    for tid in task_ids:
        (ds_root / "captions" / f"{tid}.json").write_text(json.dumps({"task_id": tid, "phrases": ["car"]}))
    if mode is not None:
        (ds_root / ".paibench_dataset_ready.json").write_text(
            json.dumps({"mode": mode, "task_ids": task_ids if mode == "demo" else ["ALL_600"], "count": len(task_ids)})
        )


def _write_fake_safetensors(path: Path, payload_bytes: int) -> None:
    header_obj = {"weight": {"dtype": "F32", "shape": [payload_bytes // 4], "data_offsets": [0, payload_bytes]}}
    header_raw = json.dumps(header_obj).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_raw)))
        fh.write(header_raw)
        fh.write(b"\x00" * payload_bytes)


def _write_fake_zip_weight(path: Path, *, min_bytes: int = 1_000_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
        if min_bytes > 0:
            zf.writestr("archive/data/0", b"\x00" * min_bytes)


def _make_fake_torch_python(
    venv_dir: Path,
    *,
    total_gpus: int = 4,
    mode: str = "probe_only",
    record_file: Path | None = None,
    write_outputs: bool = False,
    exit_code: int = 0,
    extra_script: str = "",
) -> Path:
    """Create a fake venv/bin/python handling CUDA probes and/or direct cosmos_framework.scripts.inference calls."""
    (venv_dir / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py_path = venv_dir / "bin" / "python"
    script = f"""#!{sys.executable}
import json, os, pathlib, signal, sys

argv = sys.argv[1:]
if len(argv) >= 2 and argv[0] == "-c":
    code = argv[1]
    if "torch.cuda.device_count" in code:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd is None:
            print({total_gpus})
        elif cvd.strip() in {{"", "-1", "NoDevFiles"}}:
            print(0)
        else:
            toks = [t.strip() for t in cvd.split(",") if t.strip()]
            print(min({total_gpus}, len(toks)))
        sys.exit(0)
    if "AutoProcessor.from_pretrained" in code:
        sys.exit(0)
    if "importlib.metadata" in code:
        # Verify cwd has decord.py or skip in stub
        sys.exit(0)
    sys.exit(0)

if argv[:2] == ["-m", "cosmos_framework.scripts.inference"]:
    rec = {str(record_file)!r}
    if rec:
        entry = {{
            "argv": argv,
            "cwd": os.getcwd(),
            "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "ld": os.environ.get("LD_LIBRARY_PATH"),
            "pypath": os.environ.get("PYTHONPATH"),
            "mpl": os.environ.get("MPLBACKEND"),
            "blocked_signals": list(signal.pthread_sigmask(signal.SIG_BLOCK, [])),
        }}
        with open(rec, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\\n")
    {extra_script}
    if {write_outputs!r}:
        in_file = pathlib.Path(argv[argv.index("-i") + 1])
        out_dir = pathlib.Path(argv[argv.index("-o") + 1])
        for line in in_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tid = json.loads(line)["name"]
            dst = out_dir / tid / "vision.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"v" * 52_000)
    sys.exit({exit_code})

sys.exit(0)
"""
    return _write_executable(py_path, script)


def _make_fake_eval_checkout_and_venv(
    tmp_path: Path,
    *,
    total_gpus: int = 2,
    torchrun_record: Path | None = None,
    corrupt_safetensors: bool = False,
) -> tuple[Path, Path]:
    """Build a valid offline physical-ai-bench checkout (with weights) and fake PAIBENCH_UV_ENV."""
    eval_root = tmp_path / "physical-ai-bench" / "conditional_generation"
    eval_root.mkdir(parents=True, exist_ok=True)
    (eval_root / "decord.py").write_text("# stub\n", encoding="utf-8")
    for rel in (
        "checkpoint/sam2/sam2_hiera_large.pt",
        "checkpoint/DOVER/DOVER.pth",
        "checkpoint/video_depth_anything/video_depth_anything_vits.pth",
    ):
        _write_fake_zip_weight(eval_root / rel)

    gdino_dir = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny"
    gdino_dir.mkdir(parents=True, exist_ok=True)
    for cfg in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
    ):
        (gdino_dir / cfg).write_text("{}", encoding="utf-8")
    if corrupt_safetensors:
        (gdino_dir / "model.safetensors").write_bytes(b"x")
    else:
        _write_fake_safetensors(gdino_dir / "model.safetensors", 64)

    eval_venv = tmp_path / "eval_venv"
    _make_fake_torch_python(eval_venv, total_gpus=total_gpus)
    rec_str = str(torchrun_record) if torchrun_record is not None else ""
    _write_executable(
        eval_venv / "bin" / "torchrun",
        f"""#!{sys.executable}
import json, os, sys
argv = sys.argv[1:]
out_file = argv[argv.index("--output_path") + 1]
with open(out_file, "w", encoding="utf-8") as fh:
    json.dump({{"global": {{"canny_f1": 0.491, "blur_ssim": 0.902}}}}, fh)
rec = {rec_str!r}
if rec:
    with open(rec, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{
            "argv": argv,
            "cwd": os.getcwd(),
            "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "ld": os.environ.get("LD_LIBRARY_PATH"),
            "mpl": os.environ.get("MPLBACKEND"),
            "pypath": os.environ.get("PYTHONPATH"),
        }}) + "\\n")
""",
    )
    return eval_root, eval_venv


def _load_tagged_namespace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_env: dict[str, str | None] | None = None,
    *,
    cwd: Path | None = None,
    cli_root: Path | None = None,
    tags: tuple[str, ...] = ("paibench-c-config", "paibench-c-helpers"),
) -> dict:
    clean_keys = [
        k
        for k in list(os.environ)
        if k.startswith(("PAIBENCH_", "COSMOS", "DEMO_", "EDGE_", "BLUR_", "DEPTH_", "SEG_", "_PAIBENCH_C_"))
        or k
        in {
            "CUDA_VISIBLE_DEVICES",
            "UV_PROJECT_ENVIRONMENT",
            "FORCE_INSTALL",
            "SKIP_INSTALL",
            "CONFIG_EPOCH_ID",
            "DATASET_DOWNLOAD_PENDING",
            "DOWNLOAD_MODE",
        }
    ]
    for key in clean_keys:
        monkeypatch.delenv(key, raising=False)

    default_env = {
        "PAIBENCH_C_SKIP_TOOL_BOOTSTRAP": "1",
        "COSMOS3_CACHE_ROOT": str(tmp_path / "cache"),
        "PAIBENCH_C_DATASET_ROOT": str(tmp_path / "dataset"),
        "PAIBENCH_C_OUTPUT_ROOT": str(tmp_path / "outputs"),
        "PAIBENCH_EVAL_ROOT": str(tmp_path / "physical-ai-bench" / "conditional_generation"),
        "COSMOS3_VENV_ROOT": str(tmp_path / "venvs"),
        "PAIBENCH_VENV_ROOT": str(tmp_path / "venvs"),
    }
    for k, v in default_env.items():
        monkeypatch.setenv(k, v)
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)

    run_cwd = cwd if cwd is not None else PAIBENCH_C_DIR
    monkeypatch.chdir(run_cwd)

    nb = _read_notebook()
    ns: dict = {"__name__": "__notebook_test__"}
    if cli_root is not None:
        ns["PAIBENCH_C_CLI_ROOT"] = str(cli_root)

    for tag in tags:
        matched = [
            "".join(c["source"])
            for c in nb["cells"]
            if c.get("cell_type") == "code" and tag in c.get("metadata", {}).get("tags", [])
        ]
        assert len(matched) == 1, f"Expected exactly 1 cell tagged {tag!r}, got {len(matched)}"
        exec(compile(matched[0], f"{NOTEBOOK_PATH}:{tag}", "exec"), ns)
    return ns


# ── 1. Schema, Tags, Bash Syntax & Preserved Defaults ────────────────────────


def test_notebook_schema_tags_and_preserved_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    raw = _read_notebook()
    nb_node = nbformat.read(NOTEBOOK_PATH, as_version=nbformat.NO_CONVERT)
    nbformat.validate(nb_node)
    assert raw["nbformat"] == 4 and raw["nbformat_minor"] == 4
    assert len(raw["cells"]) == 47

    config_cells = []
    helper_cells = []
    full_text_parts = []

    for idx, cell in enumerate(raw["cells"]):
        assert "id" not in cell, f"Cell {idx} must not carry nbformat 4.5 id in 4.4 notebook"
        src = "".join(cell["source"])
        full_text_parts.append(src)
        tags = cell.get("metadata", {}).get("tags", [])
        if "paibench-c-config" in tags:
            config_cells.append(idx)
        if "paibench-c-helpers" in tags:
            helper_cells.append(idx)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            if src.startswith("%%bash\n"):
                subprocess.run(["bash", "-n"], input=src.split("\n", 1)[1], text=True, check=True)
        elif cell["cell_type"] == "markdown":
            for m in re.finditer(r"```bash\n(.*?)```", src, flags=re.S):
                subprocess.run(["bash", "-n"], input=m.group(1), text=True, check=True)

    assert config_cells == [2]
    assert helper_cells == [15]
    for worker_cell_idx in (28, 33, 38, 43):
        wsrc = _cell_source(raw, worker_cell_idx)
        assert not wsrc.startswith("%%bash")
        assert "run_sharded_modality_workers" in wsrc

    joined = "\n".join(full_text_parts)
    assert "assets/prompts.json" not in joined
    assert 'entry["caption"]' not in joined
    assert "entry['caption']" not in joined
    assert "LD_LIBRARY_PATH=" not in joined
    assert "--disable-guardrails" not in joined
    assert "--no-guardrails" in joined
    for line in joined.splitlines():
        if re.search(r"\bgit\b.*\blfs\s+install\b", line):
            assert "--local" in line, f"git lfs install must be repo-local: {line}"

    # Verify preserved notebook entry-point defaults (cu130-train, dataset dir, PAIBENCH_C_DEMO_TASK, no global UV_PROJECT_ENVIRONMENT or synthetic CVD)
    ns_def = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {
            "PAIBENCH_C_DATASET_ROOT": None,
            "COSMOS3_CACHE_ROOT": None,
            "PAIBENCH_C_DEMO_TASK": "task_0007",
        },
        tags=("paibench-c-config",),
    )
    assert ns_def["COSMOS3_UV_GROUP"] == "cu130-train"
    assert ns_def["PAIBENCH_C_DATASET_ROOT"] == (PAIBENCH_C_DIR / "physical-ai-bench-conditional-generation").resolve()
    assert ns_def["DEMO_TASK_ID"] == "task_0007"
    assert "UV_PROJECT_ENVIRONMENT" not in os.environ
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


# ── 2. Exact Dict Parity Against run_paibench_c.sh Builder Oracle ────────────


def _run_shell_jsonl_oracle(modality: str, dataset_root: Path, out_dir: Path, num_samples: int) -> list[dict]:
    sh_text = LAUNCHER_PATH.read_text(encoding="utf-8")
    m = re.search(
        r'PAIBENCH_C_SPEC="\$PAIBENCH_C_ROOT/specs/\$MODALITY\.json"\s*\\\s*"\$COSMOS3_UV_ENV/bin/python" - <<\'PY\'\n(.*?)\nPY',
        sh_text,
        flags=re.S,
    )
    assert m is not None, "Could not locate embedded JSONL builder in run_paibench_c.sh"
    py_code = m.group(1)
    env = {
        **os.environ,
        "PAIBENCH_C_ROOT": str(PAIBENCH_C_DIR),
        "PAIBENCH_C_DATASET_ROOT": str(dataset_root),
        "PAIBENCH_C_OUTPUT_DIR": str(out_dir),
        "PAIBENCH_C_MODALITY": modality,
        "PAIBENCH_C_NUM_SAMPLES": str(num_samples),
        "PAIBENCH_C_SPEC": str(SPECS_DIR_PATH / f"{modality}.json"),
    }
    subprocess.run([sys.executable, "-c", py_code], env=env, check=True)
    return [
        json.loads(line) for line in (out_dir / "input.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@pytest.mark.parametrize("modality", ["edge", "blur", "depth", "seg"])
def test_build_v2v_row_exact_dict_parity_with_shell_launcher(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    modality: str,
) -> None:
    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    ds_root = tmp_path / "dataset"
    # task_0000 is 4,3; task_0200 is 16,9
    _make_fake_dataset(ds_root, ["task_0000", "task_0200"])
    tasks = ns["load_tasks_by_id"]()

    oracle_rows = _run_shell_jsonl_oracle(modality, ds_root, tmp_path / f"oracle_{modality}", 201)
    oracle_by_id = {r["name"]: r for r in oracle_rows}

    for tid in ("task_0000", "task_0200"):
        nb_row = ns["build_v2v_row"](tid, tasks[tid], modality, ds_root)
        assert nb_row == oracle_by_id[tid], f"Protocol mismatch on {modality}/{tid}"
        assert "model" not in nb_row
        assert "output_dir" not in nb_row
        assert "prompt_path" not in nb_row
        assert "negative_prompt_file" not in nb_row
        assert nb_row["num_outputs"] == 1
        assert nb_row["negative_prompt"] == tasks[tid]["negative_prompt"]

    # Synthetic seed/fps fixture catches any hardcoded 2025/30 fallback
    synth = dict(tasks["task_0000"], seed=7777, fps=24, aspect_ratio="16,9")
    synth_row = ns["build_v2v_row"]("task_0000", synth, modality, ds_root)
    assert synth_row["seed"] == 7777
    assert synth_row["fps"] == 24
    assert synth_row["aspect_ratio"] == "16,9"


def test_build_v2v_row_rejects_lfs_pointer_and_empty_media(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    ds_root = tmp_path / "dataset"
    _make_fake_dataset(ds_root, ["task_0000"])
    entry = ns["load_tasks_by_id"]()["task_0000"]

    (ds_root / entry["video_path"]).write_bytes(LFS_HEADER)
    with pytest.raises(RuntimeError, match="LFS pointer"):
        ns["build_v2v_row"]("task_0000", entry, "edge", ds_root)

    _make_fake_dataset(ds_root, ["task_0000"])
    (ds_root / entry["depth_path"]).write_bytes(b"")
    with pytest.raises(RuntimeError, match="too small"):
        ns["build_v2v_row"]("task_0000", entry, "depth", ds_root)


# ── 3. Physical Anchors, Symlinks, Competing Roots, Checkpoints & Cell 4 ─────


def test_competing_root_symlinks_checkpoints_and_cell4(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkout_a = _make_fake_framework_checkout(tmp_path / "checkout_a")
    checkout_b = _make_fake_framework_checkout(tmp_path / "checkout_b")
    nb_in_b = checkout_b / ".agents" / "skills" / "evaluation" / "cosmos3" / "generator" / "paibench_c"
    (nb_in_b / "assets").mkdir(parents=True)
    (nb_in_b / "specs").mkdir(parents=True)
    (nb_in_b / "assets" / "tasks.json").symlink_to(TASKS_JSON_PATH)
    (nb_in_b / "paibench_c_helpers.py").symlink_to(PAIBENCH_C_DIR / "paibench_c_helpers.py")
    for spec_f in SPECS_DIR_PATH.glob("*.json"):
        (nb_in_b / "specs" / spec_f.name).symlink_to(spec_f)

    # Local dir named Cosmos3-Nano in caller CWD must NOT shadow registered alias
    (checkout_a / "Cosmos3-Nano").mkdir()
    ns = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {"PAIBENCH_C_ROOT": str(nb_in_b), "PAIBENCH_C_CHECKPOINT": ""},
        cwd=checkout_a,
        tags=("paibench-c-config",),
    )
    assert ns["COSMOS_ROOT"] == checkout_b.resolve()
    assert ns["COSMOS3_REPO"] == checkout_b.resolve()
    assert ns["CHECKPOINT"] == "Cosmos3-Nano" and ns["CHECKPOINT_SLUG"] == "Cosmos3-Nano"

    # Explicit ./Cosmos3-Nano resolves to local dir with disambiguating sha8
    local_m, local_s = ns["resolve_checkpoint"]("./Cosmos3-Nano", checkout_a.resolve(), ns["PAIBENCH_C_OUTPUT_ROOT"])
    assert local_m == str((checkout_a / "Cosmos3-Nano").resolve())
    assert re.fullmatch(r"Cosmos3-Nano-[0-9a-f]{8}", local_s)

    # symlink/.. traverses physical target; dangling symlink preserved and rejected; ELOOP raises RuntimeError
    real_sub = tmp_path / "real_area" / "sub"
    real_sub.mkdir(parents=True)
    sibling = _make_fake_framework_checkout(tmp_path / "real_area" / "sibling_repo")
    sym = tmp_path / "sym_sub"
    sym.symlink_to(real_sub)
    assert ns["prepare_framework_repo_path"](f"{sym}/../sibling_repo", checkout_a) == sibling.resolve()

    dangling = tmp_path / "dangling_repo"
    dangling.symlink_to(tmp_path / "missing_target")
    assert ns["prepare_framework_repo_path"](f"{dangling}/", checkout_a).is_symlink()
    with pytest.raises(RuntimeError, match="dangling symlink"):
        ns["ensure_framework_checkout"](dangling, "https://invalid.example/repo.git")

    loop_a, loop_b = tmp_path / "loop_a", tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(RuntimeError, match="Cannot resolve"):
        ns["find_repo_root"](loop_a)

    # Cell 4 rejects non-framework dir leaving checkout_failed, and clones when missing
    nb = _read_notebook()
    cell4_src = _cell_source(nb, 4)
    non_fw = tmp_path / "not_fw"
    non_fw.mkdir()
    ns_bad = _load_tagged_namespace(monkeypatch, tmp_path, {"COSMOS3_REPO": str(non_fw)}, tags=("paibench-c-config",))
    with pytest.raises(RuntimeError, match="without pyproject.toml"):
        exec(compile(cell4_src, f"{NOTEBOOK_PATH}:cell4", "exec"), ns_bad)
    assert ns_bad["CHECKOUT_FAILED_MARKER"].is_file()

    origin_repo = _make_fake_framework_checkout(tmp_path / "origin_repo")
    subprocess.run(["git", "init", "-q", str(origin_repo)], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "config", "user.email", "t@e.com"], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "commit", "-q", "-m", "init"], check=True)

    clone_dest = tmp_path / "cloned_fw"
    ns_ok = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {"COSMOS3_REPO": str(clone_dest), "COSMOS3_GIT_URL": str(origin_repo)},
        tags=("paibench-c-config",),
    )
    exec(compile(cell4_src, f"{NOTEBOOK_PATH}:cell4", "exec"), ns_ok)
    assert not ns_ok["CHECKOUT_FAILED_MARKER"].exists()
    assert (clone_dest / "cosmos_framework").is_dir()


# ── 4. Venv Containment at Config Time AND Both Wipe Boundaries ──────────────


def test_venv_containment_enforced_at_config_and_both_wipe_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    same = tmp_path / "shared_venv"
    with pytest.raises(ValueError, match="distinct, non-nested"):
        _load_tagged_namespace(
            monkeypatch,
            tmp_path,
            {"COSMOS3_UV_ENV": str(same), "PAIBENCH_UV_ENV": str(same)},
            tags=("paibench-c-config",),
        )

    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    # Create two directories that BOTH look like verified venvs (contain pyvenv.cfg)
    cosmos_venv = ns["COSMOS3_UV_ENV"]
    cosmos_venv.mkdir(parents=True, exist_ok=True)
    (cosmos_venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (cosmos_venv / "sentinel.txt").write_text("must survive")

    # Passing cosmos_venv as eval_venv override with FORCE_INSTALL=1 MUST be rejected BEFORE rmtree!
    monkeypatch.setenv("FORCE_INSTALL", "1")
    with pytest.raises(ValueError, match="distinct, non-nested"):
        ns["ensure_paibench_evaluator"](eval_venv=cosmos_venv, allow_download=False)
    assert (cosmos_venv / "sentinel.txt").is_file()

    # Cell 6 wipe boundary MUST reject when COSMOS3_UV_ENV overlaps PAIBENCH_UV_ENV even with pyvenv.cfg!
    nb = _read_notebook()
    cell6_bash = _cell_source(nb, 6).split("\n", 1)[1]
    res_overlap = subprocess.run(
        ["bash", "-c", cell6_bash],
        env={
            **os.environ,
            "COSMOS3_UV_ENV": str(cosmos_venv),
            "PAIBENCH_UV_ENV": str(cosmos_venv),
            "FORCE_INSTALL": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_overlap.returncode != 0
    assert "distinct, non-nested" in res_overlap.stderr
    assert (cosmos_venv / "sentinel.txt").is_file()

    # Non-venv directory missing pyvenv.cfg MUST never be deleted under FORCE_INSTALL=1
    precious = tmp_path / "non_venv_dir"
    precious.mkdir()
    (precious / "data.txt").write_text("keep")
    res_missing_cfg = subprocess.run(
        ["bash", "-c", cell6_bash],
        env={
            **os.environ,
            "COSMOS3_UV_ENV": str(precious),
            "PAIBENCH_UV_ENV": str(tmp_path / "other_eval_venv"),
            "FORCE_INSTALL": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing_cfg.returncode != 0
    assert "missing pyvenv.cfg" in res_missing_cfg.stderr
    assert (precious / "data.txt").is_file()

    # Symlink alias of a protected directory pointing INSIDE a verified venv MUST be rejected at Config, Cell 6, AND Evaluator wipe boundaries!
    ds_inside_cosmos = cosmos_venv / "hidden_dataset"
    ds_inside_cosmos.mkdir(parents=True, exist_ok=True)
    (ds_inside_cosmos / "keep_ds.txt").write_text("dataset sentinel")
    ds_symlink = tmp_path / "dataset_symlink_alias"
    ds_symlink.symlink_to(ds_inside_cosmos)

    with pytest.raises(ValueError, match="overlaps or contains protected directory"):
        _load_tagged_namespace(
            monkeypatch,
            tmp_path,
            {"COSMOS3_UV_ENV": str(cosmos_venv), "PAIBENCH_C_DATASET_ROOT": str(ds_symlink)},
            tags=("paibench-c-config",),
        )

    res_sym_c6 = subprocess.run(
        ["bash", "-c", cell6_bash],
        env={
            **os.environ,
            "COSMOS3_UV_ENV": str(cosmos_venv),
            "PAIBENCH_UV_ENV": str(tmp_path / "other_eval_venv"),
            "PAIBENCH_C_DATASET_ROOT": str(ds_symlink),
            "FORCE_INSTALL": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_sym_c6.returncode != 0
    assert "overlaps or contains protected directory" in res_sym_c6.stderr
    assert (ds_inside_cosmos / "keep_ds.txt").is_file()

    # Evaluator root symlink alias pointing inside PAIBENCH_UV_ENV MUST be rejected before rmtree!
    ev_venv = tmp_path / "verified_eval_venv"
    ev_venv.mkdir(parents=True, exist_ok=True)
    (ev_venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    ev_inside = ev_venv / "nested_eval_checkout" / "conditional_generation"
    ev_inside.mkdir(parents=True, exist_ok=True)
    (ev_inside / "keep_eval.txt").write_text("eval sentinel")
    ev_symlink = tmp_path / "eval_root_symlink_alias"
    ev_symlink.symlink_to(ev_inside)
    monkeypatch.setenv("FORCE_INSTALL", "1")
    with pytest.raises(ValueError, match="overlaps or contains protected directory"):
        ns["ensure_paibench_evaluator"](eval_root=ev_symlink, eval_venv=ev_venv, allow_download=False)
    assert (ev_inside / "keep_eval.txt").is_file()


# ── 5. GPU Defaults, Cap Slicing, No nvidia-smi, Empty CVD & MAX_CP_SIZE ─────


def test_gpu_selection_defaults_cap_slicing_and_demo_max_cp_bound(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Ensure nvidia-smi is NOT required (strip PATH to minimal dirs without nvidia-smi)
    empty_bin = tmp_path / "no_smi_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    py_8gpu = _make_fake_torch_python(tmp_path / "venv8", total_gpus=8)
    py_1gpu = _make_fake_torch_python(tmp_path / "venv1", total_gpus=1)
    py_33gpu = _make_fake_torch_python(tmp_path / "venv33", total_gpus=33)

    # 8-GPU host with default COSMOS3_NUM_GPUS caps at 4
    ns8 = _load_tagged_namespace(monkeypatch, tmp_path)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert ns8["resolve_gpu_selection"](python_exe=py_8gpu, verify_runtime=True) == ["0", "1", "2", "3"]

    # 1-GPU host with default cap 4 (and explicit cap 10) slices cleanly to ["0"]
    assert ns8["resolve_gpu_selection"](python_exe=py_1gpu, verify_runtime=True) == ["0"]
    monkeypatch.setenv("COSMOS3_NUM_GPUS", "10")
    assert ns8["resolve_gpu_selection"](python_exe=py_1gpu, verify_runtime=True) == ["0"]

    # Explicit empty CUDA_VISIBLE_DEVICES="" preserved and rejected at runtime
    ns_empty = _load_tagged_namespace(monkeypatch, tmp_path, {"CUDA_VISIBLE_DEVICES": ""})
    assert os.environ["_PAIBENCH_C_USER_CVD_PRESENT"] == "1"
    with pytest.raises(RuntimeError, match="explicitly disables all GPUs"):
        ns_empty["resolve_gpu_selection"](python_exe=py_8gpu, verify_runtime=True)

    # Missing python_exe raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        ns8["resolve_gpu_selection"](python_exe=tmp_path / "nonexistent_py", verify_runtime=True)

    # MIG & GPU UUID tokens accepted and sliced
    mig_val = "GPU-11111111-2222-3333-4444-555555555555,MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee/1/0"
    ns_mig = _load_tagged_namespace(monkeypatch, tmp_path, {"CUDA_VISIBLE_DEVICES": mig_val, "COSMOS3_NUM_GPUS": "2"})
    assert ns_mig["resolve_gpu_selection"](python_exe=py_8gpu, verify_runtime=True) == mig_val.split(",")

    # Demo Cell 17 MUST reject > 32 selected GPUs (MAX_CP_SIZE=32), never silently truncate
    ns_33 = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {"COSMOS3_NUM_GPUS": "33", "COSMOS3_UV_ENV": str(py_33gpu.parent.parent)},
    )
    _make_fake_dataset(tmp_path / "dataset", ["task_0000"], mode="demo")
    nb = _read_notebook()
    with pytest.raises(ValueError, match="MAX_CP_SIZE=32"):
        exec(compile(_cell_source(nb, 17), f"{NOTEBOOK_PATH}:cell17", "exec"), ns_33)


# ── 6. Real Demo Flow (Cells 17 -> 19 -> 22 -> 23) & Direct Cell 23 Gate ─────


def test_real_demo_flow_and_cell23_tamper_provenance_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nb = _read_notebook()
    fw_repo = _make_fake_framework_checkout(tmp_path / "fw_repo")
    ds_root = tmp_path / "dataset"
    _make_fake_dataset(ds_root, ["task_0000"], mode="demo")

    demo_torchrun_log = tmp_path / "demo_torchrun.jsonl"
    eval_torchrun_log = tmp_path / "eval_torchrun.jsonl"
    cosmos_venv = tmp_path / "cosmos_venv"
    _make_fake_torch_python(cosmos_venv, total_gpus=2)
    _write_executable(
        cosmos_venv / "bin" / "torchrun",
        f"""#!{sys.executable}
import json, os, pathlib, sys
argv = sys.argv[1:]
with open({str(demo_torchrun_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "argv": argv,
        "cwd": os.getcwd(),
        "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ld": os.environ.get("LD_LIBRARY_PATH"),
        "pypath": os.environ.get("PYTHONPATH"),
        "mpl": os.environ.get("MPLBACKEND"),
    }}) + "\\n")
out_dir = pathlib.Path(argv[argv.index("-o") + 1])
in_file = pathlib.Path(argv[argv.index("-i") + 1])
for line in in_file.read_text().splitlines():
    if line.strip():
        tid = json.loads(line)["name"]
        dst = out_dir / tid / "vision.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"v" * 52_000)
""",
    )
    eval_root, eval_venv = _make_fake_eval_checkout_and_venv(tmp_path, total_gpus=2, torchrun_record=eval_torchrun_log)

    ns = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {
            "COSMOS3_REPO": str(fw_repo),
            "COSMOS3_UV_ENV": str(cosmos_venv),
            "PAIBENCH_EVAL_ROOT": str(eval_root),
            "PAIBENCH_UV_ENV": str(eval_venv),
            "PAIBENCH_EVAL_GIT_COMMIT": "",
            "PAIBENCH_EVAL_PATCH": "",
            "PAIBENCH_EVAL_SKIP_WEIGHT_SIZE_CHECK": "1",
            "COSMOS3_NUM_GPUS": "2",
            "LD_LIBRARY_PATH": "/custom/cuda/lib64",
            "PYTHONPATH": "/contaminated/jupyter/site",
            "MPLBACKEND": "module://matplotlib_inline.backend_inline",
        },
    )

    # Cell 17 (Demo setup)
    exec(compile(_cell_source(nb, 17), f"{NOTEBOOK_PATH}:cell17", "exec"), ns)
    assert os.environ["DEMO_READY"] == "ready"
    assert os.environ["DEMO_HANDOFF_CHECKPOINT"] == "Cosmos3-Nano"

    # Mutating PAIBENCH_C_CHECKPOINT after Cell 17 MUST fail closed in Cell 19 before torchrun!
    cell19_bash = _cell_source(nb, 19).split("\n", 1)[1]
    r19_mut = subprocess.run(
        ["bash", "-c", cell19_bash],
        env={**os.environ, "PAIBENCH_C_CHECKPOINT": "Cosmos3-Super"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r19_mut.returncode != 0
    assert "Checkpoint changed after Demo setup" in r19_mut.stderr
    assert not demo_torchrun_log.exists()

    # Cell 19 (Real bash demo inference cell)
    r19 = subprocess.run(["bash", "-c", cell19_bash], env=dict(os.environ), capture_output=True, text=True, check=False)
    assert r19.returncode == 0, r19.stderr
    rec19 = json.loads(demo_torchrun_log.read_text().splitlines()[-1])
    assert Path(rec19["cwd"]).resolve() == fw_repo.resolve()
    assert rec19["ld"] == "/custom/cuda/lib64"
    assert rec19["pypath"] is None and rec19["mpl"] is None
    assert "--parallelism-preset=latency" in rec19["argv"]
    assert "--cp-size=2" in rec19["argv"]
    assert "--cfgp-size=1" in rec19["argv"]
    assert "--no-guardrails" in rec19["argv"]
    assert "-o" in rec19["argv"] and "--checkpoint-path" in rec19["argv"]

    # Cell 22 (Demo eval setup)
    exec(compile(_cell_source(nb, 22), f"{NOTEBOOK_PATH}:cell22", "exec"), ns)
    assert os.environ["DEMO_EVAL_READY"] == "ready"

    # Cell 23 (Real bash demo evaluation cell) — valid run passes
    cell23_bash = _cell_source(nb, 23).split("\n", 1)[1]
    r23 = subprocess.run(["bash", "-c", cell23_bash], env=dict(os.environ), capture_output=True, text=True, check=False)
    assert r23.returncode == 0, r23.stderr
    rec23 = json.loads(eval_torchrun_log.read_text().splitlines()[-1])
    assert Path(rec23["cwd"]).resolve() == eval_root.resolve()
    assert rec23["ld"] == "/custom/cuda/lib64"
    assert rec23["mpl"] is None and rec23["pypath"] is None
    assert "--force_recompute_gt_seg" in rec23["argv"]
    assert "--force_recompute_gt_depth" in rec23["argv"]

    # Direct Cell 23 rerun tamper checks — scorer MUST NOT be called when tampered!
    demo_dir = Path(os.environ["DEMO_VIDEOS_DIR"])
    prev_calls = len(eval_torchrun_log.read_text().splitlines())

    # (a) Extra flat MP4
    extra_mp4 = demo_dir / "videos" / "task_0099.mp4"
    extra_mp4.write_bytes(b"e" * 52_000)
    r_extra = subprocess.run(
        ["bash", "-c", cell23_bash], env=dict(os.environ), capture_output=True, text=True, check=False
    )
    assert r_extra.returncode != 0
    extra_mp4.unlink()

    # (b) Tampered manifest with wrong task ID
    orig_manifest = (demo_dir / "input.jsonl").read_text()
    (demo_dir / "input.jsonl").write_text(json.dumps({"name": "task_0099"}) + "\n")
    r_man = subprocess.run(
        ["bash", "-c", cell23_bash], env=dict(os.environ), capture_output=True, text=True, check=False
    )
    assert r_man.returncode != 0
    (demo_dir / "input.jsonl").write_text(orig_manifest)

    # (c) Missing raw video
    raw_mp4 = demo_dir / "raw" / "task_0000" / "vision.mp4"
    raw_bytes = raw_mp4.read_bytes()
    raw_st = raw_mp4.stat()
    raw_mp4.unlink()
    r_raw = subprocess.run(
        ["bash", "-c", cell23_bash], env=dict(os.environ), capture_output=True, text=True, check=False
    )
    assert r_raw.returncode != 0
    raw_mp4.write_bytes(raw_bytes)
    os.utime(raw_mp4, ns=(raw_st.st_atime_ns, raw_st.st_mtime_ns))

    # (d) Unwritable existing per-task GT cache target (.pkl)
    if os.geteuid() != 0:
        pkl = ds_root / "sam2_pkls" / "task_0000.pkl"
        pkl.parent.mkdir(parents=True, exist_ok=True)
        pkl.write_bytes(b"gt")
        pkl.chmod(stat.S_IRUSR)
        try:
            r_ro = subprocess.run(
                ["bash", "-c", cell23_bash], env=dict(os.environ), capture_output=True, text=True, check=False
            )
            assert r_ro.returncode != 0
            assert "not writable" in r_ro.stderr
        finally:
            pkl.chmod(0o644)

    assert len(eval_torchrun_log.read_text().splitlines()) == prev_calls


def test_demo_bash_gates_reject_retargeted_dataset_symlink_and_live_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nb = _read_notebook()
    fw_repo = _make_fake_framework_checkout(tmp_path / "fw_repo")
    ds_v1 = tmp_path / "ds_v1"
    ds_v2 = tmp_path / "ds_v2"
    for ds_x in (ds_v1, ds_v2):
        subprocess.run(["git", "init", "-q", str(ds_x)], check=True)
        _make_fake_dataset(ds_x, ["task_0000"], mode="demo")
    ds_link = tmp_path / "dataset_link"
    ds_link.symlink_to(ds_v1)

    demo_log = tmp_path / "demo_retarget.jsonl"
    eval_log = tmp_path / "eval_retarget.jsonl"
    cosmos_venv = tmp_path / "cosmos_venv"
    _make_fake_torch_python(cosmos_venv, total_gpus=1)
    _write_executable(
        cosmos_venv / "bin" / "torchrun",
        f"""#!{sys.executable}
import json, pathlib, sys
argv = sys.argv[1:]
with open({str(demo_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
out_dir = pathlib.Path(argv[argv.index("-o") + 1])
dst = out_dir / "task_0000" / "vision.mp4"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_bytes(b"v" * 52_000)
""",
    )
    eval_root, eval_venv = _make_fake_eval_checkout_and_venv(tmp_path, total_gpus=1, torchrun_record=eval_log)

    ns = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {
            "COSMOS3_REPO": str(fw_repo),
            "COSMOS3_UV_ENV": str(cosmos_venv),
            "PAIBENCH_C_DATASET_ROOT": str(ds_link),
            "PAIBENCH_EVAL_ROOT": str(eval_root),
            "PAIBENCH_UV_ENV": str(eval_venv),
            "PAIBENCH_EVAL_GIT_COMMIT": "",
            "PAIBENCH_EVAL_PATCH": "",
            "PAIBENCH_EVAL_SKIP_WEIGHT_SIZE_CHECK": "1",
            "COSMOS3_NUM_GPUS": "1",
        },
    )

    # Prepare both Demo Inference (Cell 17 -> Cell 19) and Demo Eval (Cell 22) cleanly on ds_v1
    exec(compile(_cell_source(nb, 17), f"{NOTEBOOK_PATH}:cell17", "exec"), ns)
    cell19_bash = _cell_source(nb, 19).split("\n", 1)[1]
    assert subprocess.run(["bash", "-c", cell19_bash], env=dict(os.environ), check=False).returncode == 0
    exec(compile(_cell_source(nb, 22), f"{NOTEBOOK_PATH}:cell22", "exec"), ns)

    demo_calls_before = len(demo_log.read_text().splitlines())
    eval_calls_before = len(eval_log.read_text().splitlines()) if eval_log.exists() else 0

    # Retarget dataset_link -> ds_v2 and run Cell 11 with simulated publication failure
    ds_link.unlink()
    ds_link.symlink_to(ds_v2)

    fake_bin = tmp_path / "retarget_lfs_bin"
    _write_executable(fake_bin / "git-lfs", "#!/usr/bin/env bash\nexit 0\n")
    real_git = subprocess.run(["which", "git"], capture_output=True, text=True, check=True).stdout.strip()
    _write_executable(
        fake_bin / "git",
        f'#!/usr/bin/env bash\nif [[ "$*" == *" lfs "* ]]; then exit 0; fi\nexec {real_git} "$@"\n',
    )
    cell11_bash = _cell_source(nb, 11).split("\n", 1)[1]
    r11 = subprocess.run(
        ["bash", "-c", cell11_bash],
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
            "DOWNLOAD_MODE": "demo",
            "DEMO_TASK_IDS_SPACE": "task_0000",
            "PAIBENCH_C_TEST_FAIL_MARKER_WRITE": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r11.returncode != 0
    assert ns["failure_marker_path"](ns["COSMOS3_CACHE_ROOT"], "dataset_download_failed", ds_v2).is_file()

    # BOTH Cell 19 and Cell 23 MUST fail closed before invoking torchrun!
    r19 = subprocess.run(["bash", "-c", cell19_bash], env=dict(os.environ), capture_output=True, text=True, check=False)
    assert r19.returncode != 0
    assert "physical target changed" in r19.stderr or "failure marker active" in r19.stderr

    cell23_bash = _cell_source(nb, 23).split("\n", 1)[1]
    r23 = subprocess.run(["bash", "-c", cell23_bash], env=dict(os.environ), capture_output=True, text=True, check=False)
    assert r23.returncode != 0
    assert "physical target changed" in r23.stderr or "failure marker active" in r23.stderr

    assert len(demo_log.read_text().splitlines()) == demo_calls_before
    assert (len(eval_log.read_text().splitlines()) if eval_log.exists() else 0) == eval_calls_before


# ── 7. Real Sweep Cell (Cell 28): Direct CLI, Multi-Chunk Fail & Signals ─────


def _setup_ready_edge_sweep(ns: dict, tmp_path: Path, num_tasks: int, *, cap: int = 1) -> tuple[Path, Path]:
    mod_dir = tmp_path / "outputs" / "Cosmos3-Nano" / "edge"
    raw_dir = mod_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = mod_dir / "input.jsonl"
    rows = [{"name": f"task_{i:04d}"} for i in range(num_tasks)]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    os.environ.update(
        {
            "EDGE_FULL_MODALITY_DIR": str(mod_dir),
            "EDGE_FULL_OUTPUT_DIR": str(raw_dir),
            "EDGE_VIDEOS_DIR": str(mod_dir / "videos"),
            "EDGE_FULL_INPUT": str(manifest),
            "EDGE_HANDOFF_EPOCH": ns["CONFIG_EPOCH_ID"],
            "EDGE_HANDOFF_CHECKPOINT": ns["CHECKPOINT"],
            "EDGE_FULL_STATE": "ready",
            "PAIBENCH_C_MAX_TASKS_PER_WORKER": str(cap),
        }
    )
    return mod_dir, raw_dir


def test_real_cell28_direct_cli_stub_purge_and_multichunk_early_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nb = _read_notebook()
    cell28_src = _cell_source(nb, 28)
    fw_repo = _make_fake_framework_checkout(tmp_path / "fw_repo")
    rec_file = tmp_path / "sweep_calls.jsonl"
    cosmos_venv = tmp_path / "cosmos_venv"
    _make_fake_torch_python(cosmos_venv, total_gpus=2, record_file=rec_file, write_outputs=True, exit_code=0)

    ns = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {
            "COSMOS3_REPO": str(fw_repo),
            "COSMOS3_UV_ENV": str(cosmos_venv),
            "COSMOS3_NUM_GPUS": "2",
            "LD_LIBRARY_PATH": "/keep/cuda/lib",
            "PYTHONPATH": "/drop/jupyter",
            "MPLBACKEND": "inline",
        },
    )
    mod_dir, raw_dir = _setup_ready_edge_sweep(ns, tmp_path, num_tasks=4, cap=1)

    # Pre-seed an undersized 7 KB raw stub and a stale flat video for task_0000: planner MUST purge both!
    (raw_dir / "task_0000").mkdir(parents=True)
    (raw_dir / "task_0000" / "vision.mp4").write_bytes(b"s" * 7_000)
    (mod_dir / "videos").mkdir(parents=True)
    (mod_dir / "videos" / "task_0000.mp4").write_bytes(b"old" * 20_000)

    # Mutating PAIBENCH_C_CHECKPOINT after setup MUST fail closed in real Cell 28 before launching any worker!
    monkeypatch.setenv("PAIBENCH_C_CHECKPOINT", "Cosmos3-Super")
    with pytest.raises(RuntimeError, match="Checkpoint changed after edge setup"):
        exec(compile(cell28_src, f"{NOTEBOOK_PATH}:cell28_mut", "exec"), ns)
    assert not rec_file.exists()
    monkeypatch.setenv("PAIBENCH_C_CHECKPOINT", "Cosmos3-Nano")

    # Passing a conflicting explicit checkpoint= argument MUST ALSO fail closed with zero worker invocations!
    with pytest.raises(RuntimeError, match="Explicit checkpoint='Cosmos3-Super' conflicts"):
        ns["run_sharded_modality_workers"]("edge", checkpoint="Cosmos3-Super")
    assert not rec_file.exists()

    exec(compile(cell28_src, f"{NOTEBOOK_PATH}:cell28", "exec"), ns)
    assert ns["edge_worker_summary"] == {"status": "complete", "completed_chunks": 4, "skipped_existing": 0}
    # Per-success chunk cleanup leaves zero shard_*.jsonl behind
    assert list(mod_dir.glob("shard_*.jsonl")) == []
    # Stale flat file was purged prior to generation
    assert not (mod_dir / "videos" / "task_0000.mp4").exists()

    calls = [json.loads(ln) for ln in rec_file.read_text().splitlines()]
    assert len(calls) == 4
    for c in calls:
        assert Path(c["cwd"]).resolve() == fw_repo.resolve()
        assert c["ld"] == "/keep/cuda/lib"
        assert c["pypath"] is None and c["mpl"] is None
        assert "--parallelism-preset=latency" in c["argv"]
        assert "--no-guardrails" in c["argv"]
        assert "-o" in c["argv"] and "--checkpoint-path" in c["argv"]
        assert signal.SIGINT not in c["blocked_signals"]
        assert signal.SIGTERM not in c["blocked_signals"]

    # Multi-chunk early failure on 1 GPU with 3 pending chunks MUST terminate cleanly (NO infinite loop!)
    fail_venv = tmp_path / "fail_venv"
    _make_fake_torch_python(fail_venv, total_gpus=1, exit_code=42)
    ns_fail = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {"COSMOS3_REPO": str(fw_repo), "COSMOS3_UV_ENV": str(fail_venv), "COSMOS3_NUM_GPUS": "1"},
    )
    mod_dir2, raw_dir2 = _setup_ready_edge_sweep(ns_fail, tmp_path, num_tasks=3, cap=1)
    # Remove completed outputs from first test so all 3 chunks are pending
    for p in raw_dir2.rglob("vision.mp4"):
        p.unlink()

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="first_exit=42"):
        exec(compile(cell28_src, f"{NOTEBOOK_PATH}:cell28_fail", "exec"), ns_fail)
    assert time.monotonic() - t0 < 5.0
    # Failed chunk remains on disk for inspection
    assert (mod_dir2 / "shard_0_chunk_00.jsonl").is_file()


def test_real_cell28_subprocess_sigterm_graceful_and_sigint_resistant_escalation(tmp_path: Path) -> None:
    """Exercise actual Cell 28 execution inside a child Python kernel process receiving real OS signals."""
    fw_repo = _make_fake_framework_checkout(tmp_path / "fw_repo")

    def _run_cell28_harness(
        case_dir: Path,
        worker_extra_code: str,
        send_sig: signal.Signals,
        ready_file: Path,
        *,
        pause_ms: str = "0",
        grace_sec: str = "2.0",
    ) -> subprocess.CompletedProcess:
        venv_dir = case_dir / "cosmos_venv"
        _make_fake_torch_python(venv_dir, total_gpus=1, extra_script=worker_extra_code)
        mod_dir = case_dir / "outputs" / "Cosmos3-Nano" / "edge"
        raw_dir = mod_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        manifest = mod_dir / "input.jsonl"
        manifest.write_text(json.dumps({"name": "task_0000"}) + "\n", encoding="utf-8")

        runner = case_dir / "run_cell28.py"
        runner.write_text(
            f"""import json, os
from pathlib import Path
nb = json.loads(Path({str(NOTEBOOK_PATH)!r}).read_text())
ns = {{"__name__": "__kernel__", "PAIBENCH_C_CLI_ROOT": {str(PAIBENCH_C_DIR)!r}}}
for idx in (2, 15):
    exec(compile("".join(nb["cells"][idx]["source"]), f"cell_{{idx}}", "exec"), ns)
os.environ.update({{
    "EDGE_FULL_MODALITY_DIR": {str(mod_dir)!r},
    "EDGE_FULL_OUTPUT_DIR": {str(raw_dir)!r},
    "EDGE_VIDEOS_DIR": {str(mod_dir / "videos")!r},
    "EDGE_FULL_INPUT": {str(manifest)!r},
    "EDGE_HANDOFF_EPOCH": ns["CONFIG_EPOCH_ID"],
    "EDGE_HANDOFF_CHECKPOINT": ns["CHECKPOINT"],
    "EDGE_FULL_STATE": "ready",
}})
exec(compile("".join(nb["cells"][28]["source"]), "cell_28", "exec"), ns)
""",
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "PAIBENCH_C_SKIP_TOOL_BOOTSTRAP": "1",
            "COSMOS3_REPO": str(fw_repo),
            "COSMOS3_CACHE_ROOT": str(case_dir / "cache"),
            "PAIBENCH_C_DATASET_ROOT": str(case_dir / "dataset"),
            "PAIBENCH_C_OUTPUT_ROOT": str(case_dir / "outputs"),
            "PAIBENCH_EVAL_ROOT": str(case_dir / "eval_root" / "conditional_generation"),
            "COSMOS3_UV_ENV": str(venv_dir),
            "PAIBENCH_UV_ENV": str(case_dir / "eval_venv"),
            "COSMOS3_NUM_GPUS": "1",
            "PAIBENCH_C_WORKER_TERM_GRACE_SEC": grace_sec,
            "_PAIBENCH_C_TEST_REGISTER_PAUSE_MS": pause_ms,
        }
        env.pop("CUDA_VISIBLE_DEVICES", None)
        proc = subprocess.Popen(
            [sys.executable, str(runner)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        deadline = time.monotonic() + 8.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            assert proc.poll() is None, f"Harness exited prematurely: {proc.stderr.read()}"
            time.sleep(0.01)
        assert ready_file.is_file(), "Worker never became ready"
        proc.send_signal(send_sig)
        out, err = proc.communicate(timeout=10.0)
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)

    # Case A: SIGTERM-responsive worker exits cleanly via SIGTERM (no SIGKILL needed!)
    case_a = tmp_path / "case_a"
    pids_a = case_a / "pids.txt"
    receipt_a = case_a / "clean_term.txt"
    worker_a = f"""
    import subprocess as _sp, time as _t
    _grand = _sp.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    def _on_term(_s, _f):
        pathlib.Path({str(receipt_a)!r}).write_text("clean_term\\n")
        _grand.terminate()
        _grand.wait(timeout=2)
        sys.exit(0)
    signal.signal(signal.SIGTERM, _on_term)
    pathlib.Path({str(pids_a)!r}).write_text(f"{{os.getpid()}} {{_grand.pid}}\\n")
    _t.sleep(60)
"""
    res_a = _run_cell28_harness(case_a, worker_a, signal.SIGTERM, pids_a, grace_sec="2.5")
    assert res_a.returncode != 0
    assert receipt_a.is_file() and receipt_a.read_text().strip() == "clean_term"
    for pid_s in pids_a.read_text().split():
        with pytest.raises(OSError) as exc_info:
            os.kill(int(pid_s), 0)
        assert exc_info.value.errno == errno.ESRCH

    # Case B: SIGINT during _PAIBENCH_C_TEST_REGISTER_PAUSE_MS against SIGTERM-ignoring worker + grandchild
    case_b = tmp_path / "case_b"
    pids_b = case_b / "pids.txt"
    worker_b = f"""
    import subprocess as _sp, time as _t
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _grand = _sp.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
    pathlib.Path({str(pids_b)!r}).write_text(f"{{os.getpid()}} {{_grand.pid}}\\n")
    _t.sleep(60)
"""
    res_b = _run_cell28_harness(case_b, worker_b, signal.SIGINT, pids_b, pause_ms="180", grace_sec="0.2")
    assert res_b.returncode != 0
    for pid_s in pids_b.read_text().split():
        with pytest.raises(OSError) as exc_info:
            os.kill(int(pid_s), 0)
        assert exc_info.value.errno == errno.ESRCH


# ── 8. Three-State Readiness, Cell 10 Invalidation Order & Cell 11 Marker ────


def test_downloader_invalidation_order_external_dataset_and_three_state_machine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nb = _read_notebook()
    ns = _load_tagged_namespace(monkeypatch, tmp_path)

    # Fresh Cell 2 state is "invalid"; RUN_ALL_EDGE=False sets "disabled"
    assert os.environ["EDGE_FULL_STATE"] == "invalid"
    with pytest.raises(RuntimeError, match="EDGE_FULL_STATE='invalid'"):
        ns["run_sharded_modality_workers"]("edge")
    exec(compile(_cell_source(nb, 26), f"{NOTEBOOK_PATH}:cell26", "exec"), ns)
    assert os.environ["EDGE_FULL_STATE"] == "disabled"
    assert ns["run_sharded_modality_workers"]("edge")["status"] == "disabled"

    # Externally materialized dataset (even if an older demo marker exists for a DIFFERENT task, when NO download is pending) MUST be accepted!
    ds_root = tmp_path / "dataset"
    _make_fake_dataset(ds_root, ["task_0000", "task_0001"], mode=None)
    (ds_root / ".paibench_dataset_ready.json").write_text(
        json.dumps({"mode": "demo", "task_ids": ["task_0000"], "count": 1})
    )
    ns["verify_dataset_inputs_ready"](ds_root, ["task_0001"], "edge", require_full_mode=False)

    # Pre-set stale "ready" states, then run Cell 10 with INVALID DOWNLOAD_MODE -> ALL stages MUST be invalidated!
    os.environ["DEMO_READY"] = "ready"
    os.environ["DEMO_EVAL_READY"] = "ready"
    os.environ["EDGE_FULL_STATE"] = "ready"
    monkeypatch.setenv("PAIBENCH_C_DOWNLOAD_MODE", "bogus_mode")
    with pytest.raises(ValueError, match="DOWNLOAD_MODE"):
        exec(compile(_cell_source(nb, 10), f"{NOTEBOOK_PATH}:cell10", "exec"), ns)
    assert os.environ["DEMO_READY"] == "invalid"
    assert os.environ["DEMO_EVAL_READY"] == "invalid"
    assert os.environ["EDGE_FULL_STATE"] == "invalid"
    assert os.environ["DATASET_DOWNLOAD_PENDING"] == "1"
    ds_marker_path = ns["failure_marker_path"](ns["COSMOS3_CACHE_ROOT"], "dataset_download_failed", ds_root)
    assert ds_marker_path.is_file()

    # When download IS pending for THIS dataset and marker only covers task_0000, requesting task_0001 fails
    ds_marker_path.unlink()
    (ds_root / ".paibench_dataset_ready.json").write_text(
        json.dumps({"mode": "demo", "task_ids": ["task_0000"], "count": 1})
    )
    with pytest.raises(RuntimeError, match="does not cover requested task"):
        ns["verify_dataset_inputs_ready"](ds_root, ["task_0001"], "edge", require_full_mode=False)

    # Shared-cache isolation: Dataset A fails Cell 11 -> Dataset B succeeds Cell 11 in SAME cache -> Dataset A MUST stay failed!
    cell11_bash = _cell_source(nb, 11).split("\n", 1)[1]
    fake_bin = tmp_path / "lfs_bin"
    _write_executable(fake_bin / "git-lfs", "#!/usr/bin/env bash\nexit 0\n")
    real_git = subprocess.run(["which", "git"], capture_output=True, text=True, check=True).stdout.strip()
    _write_executable(
        fake_bin / "git",
        f'#!/usr/bin/env bash\nif [[ "$*" == *" lfs "* ]]; then exit 0; fi\nexec {real_git} "$@"\n',
    )
    ds_a = tmp_path / "ds_a"
    ds_b = tmp_path / "ds_b"
    for ds_x in (ds_a, ds_b):
        subprocess.run(["git", "init", "-q", str(ds_x)], check=True)
        _make_fake_dataset(ds_x, ["task_0000"], mode="demo")

    shared_cache = tmp_path / "shared_cache"
    shared_cache.mkdir()
    common_env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        "COSMOS3_CACHE_ROOT": str(shared_cache),
        "PAIBENCH_C_ROOT": str(PAIBENCH_C_DIR),
        "PAIBENCH_C_HF_URL": "https://invalid.example/ds.git",
        "DOWNLOAD_MODE": "demo",
        "DEMO_TASK_IDS_SPACE": "task_0000",
    }

    r_fail_a = subprocess.run(
        ["bash", "-c", cell11_bash],
        env={**common_env, "PAIBENCH_C_DATASET_ROOT": str(ds_a), "PAIBENCH_C_TEST_FAIL_MARKER_WRITE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_fail_a.returncode != 0
    marker_a = ns["failure_marker_path"](shared_cache, "dataset_download_failed", ds_a)
    marker_b = ns["failure_marker_path"](shared_cache, "dataset_download_failed", ds_b)
    assert marker_a != marker_b
    assert marker_a.is_file()
    assert not (ds_a / ".paibench_dataset_ready.json").exists()

    # Dataset B succeeds in the SAME shared cache — MUST NOT clear Dataset A's failure marker!
    r_ok_b = subprocess.run(
        ["bash", "-c", cell11_bash],
        env={**common_env, "PAIBENCH_C_DATASET_ROOT": str(ds_b)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ok_b.returncode == 0, r_ok_b.stderr
    assert (ds_b / ".paibench_dataset_ready.json").is_file()
    assert not marker_b.exists()
    assert marker_a.is_file()
    with pytest.raises(RuntimeError, match="Upstream failure marker"):
        ns["verify_dataset_inputs_ready"](ds_a, ["task_0000"], "edge", cache_root=shared_cache)

    # Dataset A recovers cleanly when rerun succeeds
    r_ok_a = subprocess.run(
        ["bash", "-c", cell11_bash],
        env={**common_env, "PAIBENCH_C_DATASET_ROOT": str(ds_a)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ok_a.returncode == 0, r_ok_a.stderr
    assert (ds_a / ".paibench_dataset_ready.json").is_file()
    assert not marker_a.exists()


# ── 9. Evaluation-Only __seed Filenames, collect_outputs & Provenance ────────


def test_eval_only_double_underscore_filenames_and_collect_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    ds_root = tmp_path / "dataset"
    task_ids = ["task_0000", "task_0001"]
    _make_fake_dataset(ds_root, task_ids, mode="demo")

    # Evaluation-only supports task_0000__2025.mp4 naming (matching compute_metrics.py)
    eval_only_dir = tmp_path / "eval_only"
    (eval_only_dir / "videos").mkdir(parents=True)
    (eval_only_dir / "videos" / "task_0000__2025.mp4").write_bytes(b"v" * 50_000)
    (eval_only_dir / "videos" / "task_0001.mp4").write_bytes(b"v" * 50_000)
    assert ns["validate_video_coverage"](eval_only_dir, task_ids, dataset_dir=ds_root) == 2

    # Duplicate normalized IDs (task_0000.mp4 + task_0000__2025.mp4) MUST be rejected
    (eval_only_dir / "videos" / "task_0000.mp4").write_bytes(b"v" * 50_000)
    with pytest.raises(RuntimeError, match="Duplicate prediction video"):
        ns["validate_video_coverage"](eval_only_dir, task_ids, dataset_dir=ds_root)

    # collect_outputs 49_999 vs 50_000 boundary, stale purge & zero-copy reuse
    mod_dir = tmp_path / "gen_run"
    raw_dir, vids_dir = mod_dir / "raw", mod_dir / "videos"
    (raw_dir / "task_0000").mkdir(parents=True)
    (raw_dir / "task_0001").mkdir(parents=True)
    (raw_dir / "task_0000" / "vision.mp4").write_bytes(b"x" * 49_999)
    (raw_dir / "task_0001" / "vision.mp4").write_bytes(b"y" * 50_000)
    vids_dir.mkdir(parents=True)
    (vids_dir / "task_0000.mp4").write_bytes(b"stale" * 15_000)
    s1 = ns["collect_outputs"](raw_dir, vids_dir, expected_task_ids=task_ids)
    assert s1 == {"ready": 1, "copied": 1, "reused": 0, "skipped_invalid": 1}
    assert not (vids_dir / "task_0000.mp4").exists()

    (raw_dir / "task_0000" / "vision.mp4").write_bytes(b"x" * 50_000)
    s2 = ns["collect_outputs"](raw_dir, vids_dir, expected_task_ids=task_ids)
    assert s2 == {"ready": 2, "copied": 1, "reused": 1, "skipped_invalid": 0}


# ── 10. Evaluator Weight Integrity, Custom Size Override & Non-Exec torchrun ─


def test_evaluator_weight_integrity_special_tokens_incomplete_and_nonexec_torchrun(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    eval_root, eval_venv = _make_fake_eval_checkout_and_venv(tmp_path)
    eval_py = eval_venv / "bin" / "python"

    # Structural validation passes on non-trivial >= 1_000_000-byte ZIPs and valid safetensors framing (no exact upstream byte counts)
    ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # A tiny 115-byte non-empty ZIP for DOVER.pth MUST be rejected
    dover_pth = eval_root / "checkpoint" / "DOVER" / "DOVER.pth"
    orig_dover = dover_pth.read_bytes()
    with zipfile.ZipFile(dover_pth, "w") as zf:
        zf.writestr("text.txt", "tiny")
    assert dover_pth.stat().st_size < 1_000_000
    with pytest.raises(RuntimeError, match="too small"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # A >=1 MB non-PyTorch ZIP (missing data.pkl) MUST be rejected
    with zipfile.ZipFile(dover_pth, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("notes.txt", b"a" * 1_050_000)
    with pytest.raises(RuntimeError, match="data.pkl"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # A >=1 MB ZIP with data.pkl but missing PyTorch version / data/ storage records MUST be rejected
    with zipfile.ZipFile(dover_pth, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
        zf.writestr("archive/padding.bin", b"\x00" * 1_050_000)
    with pytest.raises(RuntimeError, match="PyTorch ZIP archive layout"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # A CRC-corrupted PyTorch ZIP MUST be rejected
    dover_pth.write_bytes(orig_dover)
    corrupted_zip = bytearray(orig_dover)
    corrupted_zip[len(corrupted_zip) // 2] ^= 0xFF
    dover_pth.write_bytes(bytes(corrupted_zip))
    with pytest.raises(RuntimeError, match="ZIP CRC|corrupt"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)
    dover_pth.write_bytes(orig_dover)

    # Truncating 4 bytes from model.safetensors fails structural framing
    st_file = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny" / "model.safetensors"
    orig_st = st_file.read_bytes()
    st_file.write_bytes(orig_st[:-4])
    with pytest.raises(RuntimeError, match="framing mismatch|Invalid data_offsets"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # Safetensors with dtype/shape byte mismatch fails structural verification
    bad_shape_hdr = json.dumps({"w": {"dtype": "F32", "shape": [16], "data_offsets": [0, 128]}}).encode("utf-8")
    st_file.write_bytes(struct.pack("<Q", len(bad_shape_hdr)) + bad_shape_hdr + b"\x00" * 128)
    with pytest.raises(RuntimeError, match="byte-length mismatch|byte span"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # Safetensors with overlapping tensor byte ranges fails structural verification
    overlap_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
            "b": {"dtype": "F32", "shape": [8], "data_offsets": [16, 48]},
        }
    ).encode("utf-8")
    st_file.write_bytes(struct.pack("<Q", len(overlap_hdr)) + overlap_hdr + b"\x00" * 48)
    with pytest.raises(RuntimeError, match="Overlapping safetensors"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # Safetensors with an offset gap between tensors fails structural verification
    gap_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
            "b": {"dtype": "F32", "shape": [8], "data_offsets": [48, 80]},
        }
    ).encode("utf-8")
    st_file.write_bytes(struct.pack("<Q", len(gap_hdr)) + gap_hdr + b"\x00" * 80)
    with pytest.raises(RuntimeError, match="offset gap"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # Safetensors with non-string __metadata__ value fails structural verification
    bad_meta_hdr = json.dumps(
        {
            "__metadata__": {"format": 123},
            "w": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
        }
    ).encode("utf-8")
    st_file.write_bytes(struct.pack("<Q", len(bad_meta_hdr)) + bad_meta_hdr + b"\x00" * 32)
    with pytest.raises(RuntimeError, match="__metadata__"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)

    # Grounding-DINO pytorch_model.bin fallback: valid PyTorch ZIP passes, corrupt ZIP fails
    st_file.unlink()
    pt_bin = st_file.parent / "pytorch_model.bin"
    _write_fake_zip_weight(pt_bin, min_bytes=1_050_000)
    ns["verify_evaluator_checkpoints"](eval_root, eval_py)
    pt_bin.write_bytes(b"not a zip")
    with pytest.raises(RuntimeError, match="corrupt|too small"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)
    pt_bin.unlink()
    st_file.write_bytes(orig_st)

    # HuggingFace resumable .cache/*.incomplete files do NOT trip stray-partial validation
    hf_cache_inc = st_file.parent / ".cache" / "huggingface" / "download" / "model.safetensors.incomplete"
    hf_cache_inc.parent.mkdir(parents=True, exist_ok=True)
    hf_cache_inc.write_bytes(b"resumable")
    ns["verify_evaluator_checkpoints"](eval_root, eval_py)
    hf_cache_inc.unlink()

    # Missing special_tokens_map.json rejected
    stm = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny" / "special_tokens_map.json"
    stm.unlink()
    with pytest.raises(FileNotFoundError, match="special_tokens_map.json"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)
    stm.write_text("{}")

    # Leftover *.incomplete file inside checkpoint tree rejected
    inc = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny" / "model.safetensors.incomplete"
    inc.write_bytes(b"partial")
    with pytest.raises(RuntimeError, match="Incomplete evaluator checkpoint"):
        ns["verify_evaluator_checkpoints"](eval_root, eval_py)
    inc.unlink()

    # Non-executable torchrun rejected by ensure_paibench_evaluator (SKIP_INSTALL=1)
    torchrun_path = eval_venv / "bin" / "torchrun"
    torchrun_path.chmod(0o644)
    monkeypatch.setenv("PAIBENCH_EVAL_GIT_COMMIT", "")
    monkeypatch.setenv("PAIBENCH_EVAL_PATCH", "")
    monkeypatch.setenv("SKIP_INSTALL", "1")
    with pytest.raises(RuntimeError, match="unhealthy"):
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=False)
    torchrun_path.chmod(0o755)


# ── 11. Real Fresh-Shell Execution of Section 13 Option A Markdown Snippet ─────


def test_section13_markdown_snippet_fresh_shell_end_to_end(tmp_path: Path) -> None:
    nb = _read_notebook()
    md_45 = _cell_source(nb, 45)
    m = re.search(r"```bash\n(.*?)```", md_45, flags=re.S)
    assert m is not None, "Section 13 Option A bash snippet not found in Cell 45"
    snippet = m.group(1).replace('"/path/to/paibench_c"', f'"{PAIBENCH_C_DIR}"')

    all_600 = [r["task_id"] for r in json.loads(TASKS_JSON_PATH.read_text())]
    ds_root = tmp_path / "full_ds"
    _make_fake_dataset(ds_root, all_600, mode=None)

    out_root = tmp_path / "outputs"
    for mod in ("edge", "blur", "depth", "seg"):
        vids = out_root / "Cosmos3-Nano" / mod / "videos"
        vids.mkdir(parents=True)
        for tid in all_600:
            # Mix canonical and __2025 filenames to verify evaluation-only compatibility
            fname = f"{tid}__2025.mp4" if (mod == "edge" and tid == "task_0000") else f"{tid}.mp4"
            (vids / fname).write_bytes(b"v" * 50_000)

    torchrun_log = tmp_path / "s13_torchrun.jsonl"
    eval_root, eval_venv = _make_fake_eval_checkout_and_venv(tmp_path, total_gpus=2, torchrun_record=torchrun_log)
    unrelated_cwd = tmp_path / "unrelated_cwd"
    unrelated_cwd.mkdir()

    base_env = {
        **os.environ,
        "PAIBENCH_C_SKIP_TOOL_BOOTSTRAP": "1",
        "PAIBENCH_C_DATASET_ROOT": str(ds_root),
        "PAIBENCH_C_OUTPUT_ROOT": str(out_root),
        "PAIBENCH_EVAL_ROOT": str(eval_root),
        "PAIBENCH_UV_ENV": str(eval_venv),
        "COSMOS3_CACHE_ROOT": str(tmp_path / "cache"),
        "PAIBENCH_EVAL_GIT_COMMIT": "",
        "PAIBENCH_EVAL_PATCH": "",
        "SKIP_INSTALL": "1",
        "LD_LIBRARY_PATH": "/keep/cuda/lib64",
        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
        "PYTHONPATH": "/drop/this",
    }
    base_env.pop("CUDA_VISIBLE_DEVICES", None)

    # 1. Valid 600-task evaluation-only run across all 4 modalities from an unrelated fresh shell
    r_ok = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        cwd=str(unrelated_cwd),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ok.returncode == 0, f"STDOUT:\n{r_ok.stdout}\nSTDERR:\n{r_ok.stderr}"
    calls = [json.loads(ln) for ln in torchrun_log.read_text().splitlines()]
    assert len(calls) == 4
    for c in calls:
        assert Path(c["cwd"]).resolve() == eval_root.resolve()
        assert c["ld"] == "/keep/cuda/lib64"
        assert c["mpl"] is None and c["pypath"] is None
        assert "--force_recompute_gt_seg" in c["argv"]
        assert "--force_recompute_gt_depth" in c["argv"]

    # 2. Manifest-without-raw MUST be rejected by the fresh-shell snippet
    edge_dir = out_root / "Cosmos3-Nano" / "edge"
    (edge_dir / "input.jsonl").write_text("\n".join(json.dumps({"name": tid}) for tid in all_600) + "\n")
    r_noraw = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        cwd=str(unrelated_cwd),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_noraw.returncode != 0
    assert "raw output directory" in r_noraw.stderr

    # 3. 1-task smoke manifest MUST be rejected
    (edge_dir / "input.jsonl").write_text(json.dumps({"name": "task_0000"}) + "\n")
    r_smoke = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        cwd=str(unrelated_cwd),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_smoke.returncode != 0
    assert "has 1 task" in r_smoke.stderr
    (edge_dir / "input.jsonl").unlink()

    # 4. 1-byte model.safetensors MUST be rejected (with allow_download=False via invalid size/framing)
    st_file = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny" / "model.safetensors"
    st_file.write_bytes(b"x")
    r_badst = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        cwd=str(unrelated_cwd),
        env={**base_env, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_badst.returncode != 0


def test_uv_bootstrap_passes_install_dir_and_no_modify_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_uv_env = tmp_path / "uv_env.json"
    fake_curl_bin = tmp_path / "curl_bin"
    _write_executable(
        fake_curl_bin / "curl",
        f"""#!/usr/bin/env bash
cat <<'EOS'
mkdir -p "$UV_INSTALL_DIR"
_UV_CAP="{captured_uv_env}" python3 -c 'import json, os; open(os.environ["_UV_CAP"], "w").write(json.dumps({{"dir": os.environ.get("UV_INSTALL_DIR"), "no_mod": os.environ.get("UV_NO_MODIFY_PATH")}}))'
printf '#!/usr/bin/env bash\\necho uv 0.11.29\\n' > "$UV_INSTALL_DIR/uv"
chmod +x "$UV_INSTALL_DIR/uv"
EOS
""",
    )
    _write_executable(fake_curl_bin / "git-lfs", "#!/usr/bin/env bash\necho git-lfs/3.6.1\n")
    sys_dirs = [p for p in ("/usr/bin", "/bin") if Path(p).is_dir()]
    isolated_home = tmp_path / "isolated_home"
    isolated_home.mkdir()
    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setenv("PATH", os.pathsep.join([str(fake_curl_bin), *sys_dirs]))

    ns_boot = _load_tagged_namespace(
        monkeypatch,
        tmp_path,
        {"PAIBENCH_C_SKIP_TOOL_BOOTSTRAP": None},
        tags=("paibench-c-config",),
    )
    uv_meta = json.loads(captured_uv_env.read_text())
    assert uv_meta["dir"] == str(ns_boot["COSMOS3_CACHE_ROOT"] / "bin")
    assert uv_meta["no_mod"] == "1"


def test_section13_fresh_shell_full_default_bootstrap_offline(tmp_path: Path) -> None:
    """Run exact Section 13 Option A snippet with NO pre-existing evaluator checkout or venv (clone -> pin -> patch -> uv -> score)."""
    nb = _read_notebook()
    md_45 = _cell_source(nb, 45)
    m = re.search(r"```bash\n(.*?)```", md_45, flags=re.S)
    assert m is not None
    snippet = m.group(1).replace('"/path/to/paibench_c"', f'"{PAIBENCH_C_DIR}"')

    # Build a local physical-ai-bench origin git repo with TWO commits so pin checkout to commit1 is genuinely exercised
    origin_repo = tmp_path / "paibench_origin"
    cg = origin_repo / "conditional_generation"
    cg.mkdir(parents=True)
    (cg / "pyproject.toml").write_text('[project]\nname = "physical-ai-bench"\n', encoding="utf-8")
    (cg / "decord.py").write_text("# decord shim\n", encoding="utf-8")
    (cg / "target.txt").write_text("unpatched_v1\n", encoding="utf-8")
    for rel in (
        "checkpoint/sam2/sam2_hiera_large.pt",
        "checkpoint/DOVER/DOVER.pth",
        "checkpoint/video_depth_anything/video_depth_anything_vits.pth",
    ):
        _write_fake_zip_weight(cg / rel, min_bytes=1_000_000)
    gdino = cg / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny"
    gdino.mkdir(parents=True)
    for cfg in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
    ):
        (gdino / cfg).write_text("{}", encoding="utf-8")
    _write_fake_safetensors(gdino / "model.safetensors", 64)

    subprocess.run(["git", "init", "-q", "-b", "main", str(origin_repo)], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "config", "user.email", "t@e.com"], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "commit", "-q", "-m", "commit1"], check=True)
    commit1 = subprocess.run(
        ["git", "-C", str(origin_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # Create a real unified diff patch against commit1
    patch_file = tmp_path / "alignment.patch"
    patch_file.write_text(
        "diff --git a/conditional_generation/target.txt b/conditional_generation/target.txt\n"
        "--- a/conditional_generation/target.txt\n"
        "+++ b/conditional_generation/target.txt\n"
        "@@ -1 +1 @@\n"
        "-unpatched_v1\n"
        "+patched_v1\n",
        encoding="utf-8",
    )

    # Add a second commit on main so cloning HEAD lands on commit2 and pin logic must detach-checkout commit1
    (cg / "extra.txt").write_text("later commit on main\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(origin_repo), "add", "conditional_generation/extra.txt"], check=True)
    subprocess.run(["git", "-C", str(origin_repo), "commit", "-q", "-m", "commit2"], check=True)

    # Prepare 600-task dataset and flat videos for all 4 modalities
    all_600 = [r["task_id"] for r in json.loads(TASKS_JSON_PATH.read_text())]
    ds_root = tmp_path / "full_ds"
    _make_fake_dataset(ds_root, all_600, mode=None)
    out_root = tmp_path / "outputs"
    for mod in ("edge", "blur", "depth", "seg"):
        vids = out_root / "Cosmos3-Nano" / mod / "videos"
        vids.mkdir(parents=True)
        for tid in all_600:
            (vids / f"{tid}.mp4").write_bytes(b"v" * 50_000)

    # Fake uv executable that logs calls and materializes PAIBENCH_UV_ENV with stub python + torchrun
    uv_log = tmp_path / "uv_calls.jsonl"
    torchrun_log = tmp_path / "boot_torchrun.jsonl"
    fake_bin = tmp_path / "fake_bin"
    _write_executable(
        fake_bin / "uv",
        f"""#!{sys.executable}
import json, os, pathlib, sys
argv = sys.argv[1:]
venv = pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"])
with open({str(uv_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"argv": argv, "uv_env": str(venv)}}) + "\\n")
if argv[:1] == ["sync"]:
    venv.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\\n", encoding="utf-8")
    py = venv / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text('''#!{sys.executable}
import os, sys
code = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == "-c" else ""
if "torch.cuda.device_count" in code:
    print(2)
sys.exit(0)
''', encoding="utf-8")
    py.chmod(0o755)
    tr = venv / "bin" / "torchrun"
    tr.write_text('''#!{sys.executable}
import json, os, sys
argv = sys.argv[1:]
out_file = argv[argv.index("--output_path") + 1]
with open(out_file, "w", encoding="utf-8") as fh:
    json.dump({{"global": {{"canny_f1": 0.491}}}}, fh)
with open({str(torchrun_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"argv": argv, "cwd": os.getcwd()}}) + chr(10))
''', encoding="utf-8")
    tr.chmod(0o755)
sys.exit(0)
""",
    )
    _write_executable(fake_bin / "git-lfs", "#!/usr/bin/env bash\nexit 0\n")

    eval_root_dest = tmp_path / "fresh_clone" / "physical-ai-bench" / "conditional_generation"
    eval_venv_dest = tmp_path / "fresh_eval_venv"
    unrelated_cwd = tmp_path / "fresh_cwd"
    unrelated_cwd.mkdir()

    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        "PAIBENCH_C_SKIP_TOOL_BOOTSTRAP": "1",
        "PAIBENCH_C_DATASET_ROOT": str(ds_root),
        "PAIBENCH_C_OUTPUT_ROOT": str(out_root),
        "PAIBENCH_EVAL_ROOT": str(eval_root_dest),
        "PAIBENCH_UV_ENV": str(eval_venv_dest),
        "COSMOS3_CACHE_ROOT": str(tmp_path / "cache"),
        "PAIBENCH_EVAL_GIT_URL": str(origin_repo),
        "PAIBENCH_EVAL_GIT_BRANCH": "main",
        "PAIBENCH_EVAL_GIT_COMMIT": commit1,
        "PAIBENCH_EVAL_PATCH": str(patch_file),
    }
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("SKIP_INSTALL", None)
    env.pop("FORCE_INSTALL", None)

    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        cwd=str(unrelated_cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    # 1. Verified clone + auto marker + exact pin to commit1 + patch applied cleanly
    cloned_repo = eval_root_dest.parent
    assert (cloned_repo / ".git" / "paibench-auto-created").is_file()
    actual_head = subprocess.run(
        ["git", "-C", str(cloned_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert actual_head == commit1
    assert (eval_root_dest / "target.txt").read_text(encoding="utf-8") == "patched_v1\n"

    # 2. Verified uv sync followed by uv pip install with pinned sam2==1.1.0 & transformers==4.46.3
    uv_calls = [json.loads(ln) for ln in uv_log.read_text().splitlines()]
    assert len(uv_calls) >= 2
    assert uv_calls[0]["argv"] == ["sync", "--directory", str(eval_root_dest)]
    assert uv_calls[0]["uv_env"] == str(eval_venv_dest)
    assert uv_calls[1]["argv"][:2] == ["pip", "install"]
    assert "sam2==1.1.0" in uv_calls[1]["argv"] and "transformers==4.46.3" in uv_calls[1]["argv"]

    # 3. Verified all 4 modalities scored via torchrun in cwd=eval_root_dest
    tr_calls = [json.loads(ln) for ln in torchrun_log.read_text().splitlines()]
    assert len(tr_calls) == 4
    for tc in tr_calls:
        assert Path(tc["cwd"]).resolve() == eval_root_dest.resolve()
        assert "--force_recompute_gt_seg" in tc["argv"]
        assert "--force_recompute_gt_depth" in tc["argv"]


# ── 17. Relocated Cosmos Evaluation-Folder Layouts Without PAIBENCH_C_ROOT ───


def _populate_relocated_paibench_c(recipe_dir: Path) -> Path:
    (recipe_dir / "assets").mkdir(parents=True, exist_ok=True)
    (recipe_dir / "specs").mkdir(parents=True, exist_ok=True)
    (recipe_dir / "assets" / "tasks.json").symlink_to(TASKS_JSON_PATH)
    (recipe_dir / "paibench_c_helpers.py").symlink_to(PAIBENCH_C_DIR / "paibench_c_helpers.py")
    for spec_f in SPECS_DIR_PATH.glob("*.json"):
        (recipe_dir / "specs" / spec_f.name).symlink_to(spec_f)
    return recipe_dir.resolve()


@pytest.mark.parametrize(
    "layout_name,rel_recipe,with_cookbook_md,add_nested_legacy_cookbooks,symlink_agents_to_skills",
    [
        ("top-level-eval-bare", Path("evaluation/cosmos3/generator/paibench_c"), False, False, False),
        ("top-level-eval-cookbook", Path("evaluation/cosmos3/generator/paibench_c"), True, False, False),
        ("skills-eval-bare", Path("skills/evaluation/cosmos3/generator/paibench_c"), False, False, False),
        ("skills-eval-symlinked", Path("skills/evaluation/cosmos3/generator/paibench_c"), True, False, True),
        ("agents-skills-eval", Path(".agents/skills/evaluation/cosmos3/generator/paibench_c"), False, True, False),
        ("claude-skills-eval", Path(".claude/skills/evaluation/cosmos3/generator/paibench_c"), False, False, False),
    ],
)
def test_relocated_cosmos_layouts_autodiscover_without_paibench_c_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    layout_name: str,
    rel_recipe: Path,
    with_cookbook_md: bool,
    add_nested_legacy_cookbooks: bool,
    symlink_agents_to_skills: bool,
) -> None:
    """Starting from a relocated Cosmos checkout root, subdir, or recipe dir discovers paibench_c without PAIBENCH_C_ROOT."""
    external_fw = _make_fake_framework_checkout(tmp_path / f"fw-{layout_name}")
    cosmos = tmp_path / f"cosmos-{layout_name}"
    cosmos.mkdir(parents=True)
    if with_cookbook_md:
        (cosmos / "COOKBOOK.md").write_text("# Cookbook\n", encoding="utf-8")
    recipe_dir = _populate_relocated_paibench_c(cosmos / rel_recipe)
    if add_nested_legacy_cookbooks:
        (cosmos / ".agents" / "skills" / "cookbooks" / "cosmos3").mkdir(parents=True, exist_ok=True)
    if symlink_agents_to_skills:
        (cosmos / ".agents" / "skills").mkdir(parents=True, exist_ok=True)
        (cosmos / ".agents" / "skills" / "evaluation").symlink_to(Path("../../skills/evaluation"))
    docs_subdir = cosmos / "docs"
    docs_subdir.mkdir()

    # 1. Starting from Cosmos checkout root, docs subdir, and recipe dir all work WITHOUT PAIBENCH_C_ROOT.
    for start_dir in (cosmos, docs_subdir, recipe_dir):
        ns = _load_tagged_namespace(
            monkeypatch,
            tmp_path / f"run-{layout_name}-{start_dir.name}",
            {"COSMOS3_REPO": str(external_fw)},
            cwd=start_dir,
            tags=("paibench-c-config",),
        )
        assert ns["PAIBENCH_C_NOTEBOOK_ROOT"] == recipe_dir
        assert ns["PAIBENCH_C_ROOT"] == recipe_dir
        assert ns["COSMOS_ROOT"] == cosmos.resolve()
        assert ns["COSMOS3_REPO"] == external_fw.resolve()

    # 2. Without COSMOS3_REPO, default discovery anchors packages/cosmos-framework at <cosmos> (not skills/ or .agents/).
    nested_fw = _make_fake_framework_checkout(cosmos / "packages" / "cosmos-framework")
    ns_default = _load_tagged_namespace(
        monkeypatch,
        tmp_path / f"run-default-{layout_name}",
        cwd=cosmos,
        tags=("paibench-c-config",),
    )
    assert ns_default["PAIBENCH_C_NOTEBOOK_ROOT"] == recipe_dir
    assert ns_default["COSMOS_ROOT"] == cosmos.resolve()
    assert ns_default["COSMOS3_REPO"] == nested_fw.resolve()


def test_nested_cosmos_and_framework_checkouts_anchor_owning_recipe_and_eloop_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Nested Cosmos/Framework checkouts pick the nearest owning recipe, anchor default COSMOS3_REPO, and classify ELOOP."""
    # Case 1: Relocated Cosmos checkout nested inside an outer Framework checkout (with and without an outer recipe).
    for with_outer_recipe in (False, True):
        outer_fw = _make_fake_framework_checkout(tmp_path / f"outer-fw-{int(with_outer_recipe)}")
        if with_outer_recipe:
            _populate_relocated_paibench_c(
                outer_fw / ".agents" / "skills" / "evaluation" / "cosmos3" / "generator" / "paibench_c"
            )
        nested_cosmos = outer_fw / "nested" / "cosmos"
        inner_recipe = _populate_relocated_paibench_c(
            nested_cosmos / "evaluation" / "cosmos3" / "generator" / "paibench_c"
        )
        inner_fw = _make_fake_framework_checkout(nested_cosmos / "packages" / "cosmos-framework")
        docs_dir = nested_cosmos / "docs"
        docs_dir.mkdir(parents=True)

        for start_dir in (nested_cosmos, docs_dir, inner_recipe):
            ns = _load_tagged_namespace(
                monkeypatch,
                tmp_path / f"nested-run-{int(with_outer_recipe)}-{start_dir.name}",
                cwd=start_dir,
                tags=("paibench-c-config",),
            )
            assert ns["PAIBENCH_C_NOTEBOOK_ROOT"] == inner_recipe
            assert ns["COSMOS_ROOT"] == nested_cosmos.resolve()
            assert ns["COSMOS3_REPO"] == inner_fw.resolve()

    # Case 2: Launching from a nested Framework checkout without a recipe finds the enclosing Cosmos checkout's recipe.
    enclosing_cosmos = tmp_path / "enclosing-cosmos"
    enclosing_recipe = _populate_relocated_paibench_c(
        enclosing_cosmos / "skills" / "evaluation" / "cosmos3" / "generator" / "paibench_c"
    )
    nested_fw_only = _make_fake_framework_checkout(enclosing_cosmos / "packages" / "cosmos-framework")
    ns_reverse = _load_tagged_namespace(
        monkeypatch,
        tmp_path / "reverse-nested-run",
        cwd=nested_fw_only,
        tags=("paibench-c-config",),
    )
    assert ns_reverse["PAIBENCH_C_NOTEBOOK_ROOT"] == enclosing_recipe
    assert ns_reverse["COSMOS_ROOT"] == enclosing_cosmos.resolve()
    assert ns_reverse["COSMOS3_REPO"] == nested_fw_only.resolve()

    # Case 3: Separate Cosmos checkout named `skills/` inside an outer Framework checkout respects its own checkout boundary.
    outer_fw_skills = _make_fake_framework_checkout(tmp_path / "outer-fw-with-skills-repo")
    skills_cosmos = outer_fw_skills / "skills"
    skills_cosmos.mkdir()
    (skills_cosmos / "COOKBOOK.md").write_text("# Cookbook\n", encoding="utf-8")
    skills_recipe = _populate_relocated_paibench_c(
        skills_cosmos / "evaluation" / "cosmos3" / "generator" / "paibench_c"
    )
    skills_pkg_fw = _make_fake_framework_checkout(skills_cosmos / "packages" / "cosmos-framework")
    skills_docs = skills_cosmos / "docs"
    skills_docs.mkdir()
    for start_dir, extra in (
        (skills_cosmos, None),
        (skills_docs, None),
        (skills_recipe, None),
        (skills_docs, {"PAIBENCH_C_ROOT": str(skills_recipe)}),
    ):
        ns_skills = _load_tagged_namespace(
            monkeypatch,
            tmp_path / f"skills-boundary-{start_dir.name}-{bool(extra)}",
            extra,
            cwd=start_dir,
            tags=("paibench-c-config",),
        )
        assert ns_skills["PAIBENCH_C_NOTEBOOK_ROOT"] == skills_recipe
        assert ns_skills["COSMOS_ROOT"] == skills_cosmos.resolve()
        assert ns_skills["COSMOS3_REPO"] == skills_pkg_fw.resolve()

    # Case 4: Bare and nested relocated Cosmos callers + standalone external PAIBENCH_C_ROOT keep the closer Cosmos default.
    standalone_recipe = _populate_relocated_paibench_c(tmp_path / "external-standalone-recipe")
    for label, with_outer_fw, with_cookbook_md in (
        ("bare-top", False, False),
        ("nested-bare", True, False),
        ("nested-cookbook", True, True),
    ):
        if with_outer_fw:
            parent_fw = _make_fake_framework_checkout(tmp_path / f"outer-fw-{label}")
            caller_cosmos = parent_fw / "vendor" / "cosmos"
        else:
            caller_cosmos = tmp_path / f"caller-cosmos-{label}"
        caller_cosmos.mkdir(parents=True, exist_ok=True)
        if with_cookbook_md:
            (caller_cosmos / "COOKBOOK.md").write_text("# Cookbook\n", encoding="utf-8")
        _populate_relocated_paibench_c(caller_cosmos / "evaluation" / "cosmos3" / "generator" / "paibench_c")
        caller_fw = _make_fake_framework_checkout(caller_cosmos / "packages" / "cosmos-framework")
        caller_docs = caller_cosmos / "docs"
        caller_docs.mkdir()
        for start_dir in (caller_cosmos, caller_docs):
            ns_caller = _load_tagged_namespace(
                monkeypatch,
                tmp_path / f"caller-override-{label}-{start_dir.name}",
                {"PAIBENCH_C_ROOT": str(standalone_recipe)},
                cwd=start_dir,
                tags=("paibench-c-config",),
            )
            assert ns_caller["PAIBENCH_C_NOTEBOOK_ROOT"] == standalone_recipe
            assert ns_caller["COSMOS_ROOT"] == caller_cosmos.resolve()
            assert ns_caller["COSMOS3_REPO"] == caller_fw.resolve()

    # Case 5: Looping COSMOS3_REPO symlink leaf reports symlink loop rather than dangling symlink.
    loop_a = tmp_path / "repo_loop_a"
    loop_b = tmp_path / "repo_loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(RuntimeError, match="symlink loop"):
        ns_reverse["ensure_framework_checkout"](loop_a, "https://invalid.example/repo.git")


def test_helpers_extracted_and_zero_notebook_self_exec() -> None:
    """Reusable orchestration code lives in paibench_c_helpers.py; notebook cells stay concise with zero .ipynb self-exec."""
    helpers_path = PAIBENCH_C_DIR / "paibench_c_helpers.py"
    assert helpers_path.is_file()
    helpers_src = helpers_path.read_text(encoding="utf-8")
    assert "urllib.request" not in helpers_src
    assert "EXPECTED_EVAL_WEIGHT_SPECS" not in helpers_src
    assert "EXPECTED_GDINO_SAFETENSORS_BYTES" not in helpers_src
    assert "get_checkpoint.sh" in helpers_src

    nb = _read_notebook()
    cell2_lines = _cell_source(nb, 2).splitlines()
    cell15_lines = _cell_source(nb, 15).splitlines()
    cell17_src = _cell_source(nb, 17)
    cell19_src = _cell_source(nb, 19)
    cell23_src = _cell_source(nb, 23)
    cell45_src = _cell_source(nb, 45)
    assert len(cell2_lines) < 120
    assert len(cell15_lines) < 30
    assert "spec_from_file_location" in "\n".join(cell2_lines)
    assert "export_config_namespace" in "\n".join(cell2_lines)
    assert "export_helpers_namespace" in "\n".join(cell15_lines)
    assert "materialize_inference_checkpoint" in cell17_src
    assert "DEMO_CHECKPOINT_ARG" in cell19_src
    assert "exec(" not in cell23_src and 'paibench_c_helpers.py" validate-demo-eval' in cell23_src
    assert "exec(" not in cell45_src and 'paibench_c_helpers.py" evaluate' in cell45_src


def test_resolve_checkpoint_supports_hf_repo_ids_uris_and_local_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    resolve_checkpoint = ns["resolve_checkpoint"]
    materialize_inference_checkpoint = ns["materialize_inference_checkpoint"]
    out_root = ns["PAIBENCH_C_OUTPUT_ROOT"]
    cwd = tmp_path / "caller_cwd"
    cwd.mkdir()

    # 1. Official nvidia/<registered> repo IDs and hf:// URIs map directly to native registered names.
    ckpt_nv, slug_nv = resolve_checkpoint("nvidia/Cosmos3-Nano", cwd, out_root)
    assert ckpt_nv == "Cosmos3-Nano"
    assert slug_nv == "Cosmos3-Nano"
    assert materialize_inference_checkpoint(ckpt_nv) == "Cosmos3-Nano"

    ckpt_hf_nv, slug_hf_nv = resolve_checkpoint("hf://nvidia/Cosmos3-Super", cwd, out_root)
    assert ckpt_hf_nv == "Cosmos3-Super"
    assert slug_hf_nv == "Cosmos3-Super"
    assert materialize_inference_checkpoint(ckpt_hf_nv) == "Cosmos3-Super"

    # 2. Custom HuggingFace org/repo IDs & hf:// URIs canonicalize to explicit hf:// scheme with collision-safe slugs.
    ckpt_custom, slug_custom = resolve_checkpoint("my-org/custom-cosmos.v2", cwd, out_root)
    assert ckpt_custom == "hf://my-org/custom-cosmos.v2"
    assert re.fullmatch(r"hf-my-org-custom-cosmos\.v2-[0-9a-f]{8}", slug_custom)

    ckpt_hf_custom, slug_hf_custom = resolve_checkpoint("hf://my-org/custom-cosmos.v2", cwd, out_root)
    assert ckpt_hf_custom == "hf://my-org/custom-cosmos.v2"
    assert slug_hf_custom == slug_custom

    # Distinct org/repo pairs that normalize to the same stem must not collide.
    _, slug_a = resolve_checkpoint("a-b/c", cwd, out_root)
    _, slug_b = resolve_checkpoint("a/b-c", cwd, out_root)
    assert slug_a != slug_b

    # Malformed hf:// URIs are rejected.
    for bad_hf in ("hf://onlyone", "hf://org/..", "hf://org/bad repo"):
        with pytest.raises(ValueError, match="Invalid HuggingFace"):
            resolve_checkpoint(bad_hf, cwd, out_root)

    # 3. Custom HF repo IDs materialize via huggingface_hub.snapshot_download inside cosmos3_venv
    #    preserving HF_TOKEN/HF_HOME, NEVER falling back to same-named local directories, and
    #    pinning the resolved revision across resumes.
    snap_dir_a = tmp_path / "hf_cache" / "snapshots" / "rev_a1111111"
    snap_dir_b = tmp_path / "hf_cache" / "snapshots" / "rev_b2222222"
    snap_dir_a.mkdir(parents=True)
    snap_dir_b.mkdir(parents=True)
    capture_hf = tmp_path / "hf_download_capture.jsonl"
    latest_rev_file = tmp_path / "hub_latest_rev.txt"
    latest_rev_file.write_text("rev_a1111111", encoding="utf-8")
    worker_ckpt_log = tmp_path / "worker_ckpt_log.jsonl"
    fake_venv = tmp_path / "fake_cosmos3_venv"
    (fake_venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (fake_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    _write_executable(
        fake_venv / "bin" / "python",
        f"""#!{sys.executable}
import json, os, pathlib, sys, types

mod = types.ModuleType("huggingface_hub")
def snapshot_download(repo_id, token=None, revision=None):
    latest = pathlib.Path({str(latest_rev_file)!r}).read_text(encoding="utf-8").strip()
    chosen = revision if revision else latest
    rec = {{
        "repo_id": repo_id,
        "token": token,
        "revision": revision,
        "chosen": chosen,
        "hf_home": os.environ.get("HF_HOME"),
        "pypath": os.environ.get("PYTHONPATH"),
    }}
    with pathlib.Path({str(capture_hf)!r}).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\\n")
    return str(pathlib.Path({str(tmp_path / "hf_cache" / "snapshots")!r}) / chosen)
mod.snapshot_download = snapshot_download
sys.modules["huggingface_hub"] = mod

if len(sys.argv) >= 3 and sys.argv[1] == "-c":
    code = sys.argv[2]
    sys.argv = [sys.argv[0], *sys.argv[3:]]
    exec(code, {{"__name__": "__main__"}})
elif sys.argv[1:3] == ["-m", "cosmos_framework.scripts.inference"]:
    ckpt = sys.argv[sys.argv.index("--checkpoint-path") + 1]
    out_dir = pathlib.Path(sys.argv[sys.argv.index("-o") + 1])
    inp = pathlib.Path(sys.argv[sys.argv.index("-i") + 1])
    for line in inp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        with pathlib.Path({str(worker_ckpt_log)!r}).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"task": row["name"], "ckpt": ckpt}}) + "\\n")
        v = out_dir / row["name"] / "vision.mp4"
        v.parent.mkdir(parents=True, exist_ok=True)
        v.write_bytes(b"0" * 60000)
""",
    )
    monkeypatch.setenv("HF_TOKEN", "hf_custom_secret")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("PYTHONPATH", "/drop/me")

    # Even when a same-named local directory exists in CWD, hf://org/repo MUST stay remote (never pick local dir).
    local_collision = cwd / "my-org" / "custom-cosmos.v2"
    local_collision.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    resolved_snap = materialize_inference_checkpoint("hf://my-org/custom-cosmos.v2", cosmos3_venv=fake_venv)
    assert Path(resolved_snap) == snap_dir_a.resolve()
    assert Path(resolved_snap) != local_collision.resolve()
    hf_calls = [json.loads(ln) for ln in capture_hf.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert hf_calls[-1] == {
        "repo_id": "my-org/custom-cosmos.v2",
        "token": "hf_custom_secret",
        "revision": None,
        "chosen": "rev_a1111111",
        "hf_home": str(tmp_path / "hf_home"),
        "pypath": None,
    }

    # Sharded modality workers stay remote despite local_collision AND pin the Hub revision across resumes.
    ns_hf = _load_tagged_namespace(
        monkeypatch,
        tmp_path / "hf_cfg",
        {
            "PAIBENCH_C_ROOT": str(PAIBENCH_C_DIR),
            "PAIBENCH_C_CHECKPOINT": "hf://my-org/custom-cosmos.v2",
        },
        cwd=cwd,
    )
    assert ns_hf["CHECKPOINT"] == "hf://my-org/custom-cosmos.v2"
    fw_repo = _make_fake_framework_checkout(tmp_path / "fw_for_hf")
    ckpt_out_root = tmp_path / "hf_sweep_root"
    run_dir = ckpt_out_root / "edge"
    manifest_p = run_dir / "input.jsonl"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps({"name": "task_hf_001"}) + "\n", encoding="utf-8")
    monkeypatch.setenv("EDGE_FULL_STATE", "ready")
    monkeypatch.setenv("EDGE_HANDOFF_EPOCH", ns_hf["CONFIG_EPOCH_ID"])
    monkeypatch.setenv("EDGE_HANDOFF_CHECKPOINT", "hf://my-org/custom-cosmos.v2")
    monkeypatch.setenv("EDGE_FULL_INPUT", str(manifest_p))
    monkeypatch.setenv("EDGE_FULL_OUTPUT_DIR", str(run_dir / "outputs"))
    monkeypatch.setenv("EDGE_FULL_MODALITY_DIR", str(run_dir))
    ns_hf["run_sharded_modality_workers"](
        "edge",
        cosmos3_repo=fw_repo,
        cosmos3_venv=fake_venv,
        checkpoint="hf://my-org/custom-cosmos.v2",
        gpu_tokens_override=["0"],
    )
    pin_file = ckpt_out_root / ".hf_checkpoint_revision.json"
    assert pin_file.is_file()
    assert json.loads(pin_file.read_text(encoding="utf-8"))["revision"] == "rev_a1111111"

    # Upstream Hub advances to rev_b2222222; resuming the sweep MUST stay pinned to rev_a1111111.
    latest_rev_file.write_text("rev_b2222222", encoding="utf-8")
    manifest_p.write_text(
        json.dumps({"name": "task_hf_001"}) + "\n" + json.dumps({"name": "task_hf_002"}) + "\n",
        encoding="utf-8",
    )
    ns_hf["run_sharded_modality_workers"](
        "edge",
        cosmos3_repo=fw_repo,
        cosmos3_venv=fake_venv,
        checkpoint="hf://my-org/custom-cosmos.v2",
        gpu_tokens_override=["0"],
    )
    worker_rows = [json.loads(ln) for ln in worker_ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["task"] for r in worker_rows] == ["task_hf_001", "task_hf_002"]
    assert all(Path(r["ckpt"]) == snap_dir_a.resolve() for r in worker_rows)

    # Removing the revision pin while outputs already exist (even in a DIFFERENT modality under the
    # same shared pin!) MUST fail fast rather than creating a new revision B pin alongside revision A.
    pin_file.unlink()
    with pytest.raises(RuntimeError, match="without a pinned HuggingFace revision"):
        ns_hf["run_sharded_modality_workers"](
            "edge",
            cosmos3_repo=fw_repo,
            cosmos3_venv=fake_venv,
            checkpoint="hf://my-org/custom-cosmos.v2",
            gpu_tokens_override=["0"],
        )

    blur_dir = ckpt_out_root / "blur"
    blur_manifest = blur_dir / "input.jsonl"
    blur_manifest.parent.mkdir(parents=True, exist_ok=True)
    blur_manifest.write_text(json.dumps({"name": "task_blur_001"}) + "\n", encoding="utf-8")
    monkeypatch.setenv("BLUR_FULL_STATE", "ready")
    monkeypatch.setenv("BLUR_HANDOFF_EPOCH", ns_hf["CONFIG_EPOCH_ID"])
    monkeypatch.setenv("BLUR_HANDOFF_CHECKPOINT", "hf://my-org/custom-cosmos.v2")
    monkeypatch.setenv("BLUR_FULL_INPUT", str(blur_manifest))
    monkeypatch.setenv("BLUR_FULL_OUTPUT_DIR", str(blur_dir / "outputs"))
    monkeypatch.setenv("BLUR_FULL_MODALITY_DIR", str(blur_dir))
    with pytest.raises(RuntimeError, match="without a pinned HuggingFace revision"):
        ns_hf["run_sharded_modality_workers"](
            "blur",
            cosmos3_repo=fw_repo,
            cosmos3_venv=fake_venv,
            checkpoint="hf://my-org/custom-cosmos.v2",
            gpu_tokens_override=["0"],
        )
    assert not pin_file.exists()

    # Concurrent first-publication race: if another caller publishes rev_a1111111 while this caller
    # resolved rev_b2222222, exclusive publication MUST NOT overwrite the pin and MUST adopt rev_a1111111.
    race_pin = tmp_path / "race_run" / ".hf_checkpoint_revision.json"
    race_venv = tmp_path / "race_cosmos3_venv"
    (race_venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (race_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    _write_executable(
        race_venv / "bin" / "python",
        f"""#!{sys.executable}
import json, pathlib, sys, types

mod = types.ModuleType("huggingface_hub")
def snapshot_download(repo_id, token=None, revision=None):
    pin = pathlib.Path({str(race_pin)!r})
    if revision is None:
        # Simulate a concurrent peer winning the initial pin publication with rev_a1111111
        # right before this caller finishes resolving rev_b2222222.
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(json.dumps({{
            "repo_id": repo_id,
            "revision": "rev_a1111111",
            "snapshot_path": {str(snap_dir_a.resolve())!r},
        }}), encoding="utf-8")
        return {str(snap_dir_b.resolve())!r}
    return str(pathlib.Path({str(tmp_path / "hf_cache" / "snapshots")!r}) / revision)
mod.snapshot_download = snapshot_download
sys.modules["huggingface_hub"] = mod
code = sys.argv[2]
sys.argv = [sys.argv[0], *sys.argv[3:]]
exec(code, {{"__name__": "__main__"}})
""",
    )
    race_resolved = materialize_inference_checkpoint(
        "hf://my-org/custom-cosmos.v2",
        cosmos3_venv=race_venv,
        revision_pin_file=race_pin,
    )
    assert Path(race_resolved) == snap_dir_a.resolve()
    assert json.loads(race_pin.read_text(encoding="utf-8"))["revision"] == "rev_a1111111"

    # Force the non-hardlink fallback path (os.link raises EXDEV): verify atomic publication and race adoption.
    orig_link = os.link
    fallback_pin = tmp_path / "fallback_run" / ".hf_checkpoint_revision.json"
    monkeypatch.setattr(os, "link", lambda _src, _dst: (_ for _ in ()).throw(OSError(errno.EXDEV, "no hardlinks")))
    fb_first = materialize_inference_checkpoint(
        "hf://my-org/custom-cosmos.v2",
        cosmos3_venv=fake_venv,
        revision_pin_file=fallback_pin,
    )
    assert Path(fb_first) == snap_dir_b.resolve()
    assert json.loads(fallback_pin.read_text(encoding="utf-8"))["revision"] == "rev_b2222222"

    # Race under forced fallback: pre-existing winner is never overwritten and loser adopts winning revision.
    race_pin_fb = tmp_path / "race_fb_run" / ".hf_checkpoint_revision.json"
    race_fb_venv = tmp_path / "race_fb_venv"
    (race_fb_venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (race_fb_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    _write_executable(
        race_fb_venv / "bin" / "python",
        f"""#!{sys.executable}
import json, pathlib, sys, types

mod = types.ModuleType("huggingface_hub")
def snapshot_download(repo_id, token=None, revision=None):
    pin = pathlib.Path({str(race_pin_fb)!r})
    if revision is None:
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(json.dumps({{
            "repo_id": repo_id,
            "revision": "rev_a1111111",
            "snapshot_path": {str(snap_dir_a.resolve())!r},
        }}), encoding="utf-8")
        return {str(snap_dir_b.resolve())!r}
    return str(pathlib.Path({str(tmp_path / "hf_cache" / "snapshots")!r}) / revision)
mod.snapshot_download = snapshot_download
sys.modules["huggingface_hub"] = mod
code = sys.argv[2]
sys.argv = [sys.argv[0], *sys.argv[3:]]
exec(code, {{"__name__": "__main__"}})
""",
    )
    fb_race_resolved = materialize_inference_checkpoint(
        "hf://my-org/custom-cosmos.v2",
        cosmos3_venv=race_fb_venv,
        revision_pin_file=race_pin_fb,
    )
    assert Path(fb_race_resolved) == snap_dir_a.resolve()
    assert json.loads(race_pin_fb.read_text(encoding="utf-8"))["revision"] == "rev_a1111111"

    # Mixed-path concurrency: a fallback publisher (os.link -> EXDEV) and a normal hardlink publisher
    # racing on the same pin file MUST serialize via the shared lock and converge on one revision.
    mixed_pin = tmp_path / "mixed_race" / ".hf_checkpoint_revision.json"
    mixed_lock = mixed_pin.parent / f".{mixed_pin.name}.lock"
    fallback_tid: list[int] = []
    mixed_results: list[str] = []
    mixed_errors: list[BaseException] = []
    import threading

    barrier = threading.Barrier(2)

    def _mixed_link(src: object, dst: object) -> None:
        if fallback_tid and threading.get_ident() == fallback_tid[0]:
            raise OSError(errno.EXDEV, "simulated EXDEV on fallback caller")
        orig_link(src, dst)

    monkeypatch.setattr(os, "link", _mixed_link)
    venv_a = tmp_path / "mixed_venv_a"
    venv_b = tmp_path / "mixed_venv_b"
    for venv_dir, default_rev in ((venv_a, "rev_a1111111"), (venv_b, "rev_b2222222")):
        (venv_dir / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
        (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
        _write_executable(
            venv_dir / "bin" / "python",
            f"""#!{sys.executable}
import pathlib, sys, types
mod = types.ModuleType("huggingface_hub")
def snapshot_download(repo_id, token=None, revision=None):
    chosen = revision if revision else {default_rev!r}
    return str(pathlib.Path({str(tmp_path / "hf_cache" / "snapshots")!r}) / chosen)
mod.snapshot_download = snapshot_download
sys.modules["huggingface_hub"] = mod
code = sys.argv[2]
sys.argv = [sys.argv[0], *sys.argv[3:]]
exec(code, {{"__name__": "__main__"}})
""",
        )

    def _run_caller(venv_dir: Path, is_fallback: bool) -> None:
        try:
            if is_fallback:
                fallback_tid.append(threading.get_ident())
            barrier.wait(timeout=10)
            res = materialize_inference_checkpoint(
                "hf://my-org/custom-cosmos.v2",
                cosmos3_venv=venv_dir,
                revision_pin_file=mixed_pin,
            )
            mixed_results.append(res)
        except BaseException as exc:  # pragma: no cover
            mixed_errors.append(exc)

    t1 = threading.Thread(target=_run_caller, args=(venv_a, True))
    t2 = threading.Thread(target=_run_caller, args=(venv_b, False))
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert not mixed_errors, f"Mixed-path race errors: {mixed_errors!r}"
    assert len(mixed_results) == 2
    assert mixed_results[0] == mixed_results[1]
    assert mixed_lock.is_file()
    assert json.loads(mixed_pin.read_text(encoding="utf-8"))["revision"] == Path(mixed_results[0]).name

    # Demo path (Cell 17) also ignores local_collision for hf:// URIs and pins its revision.
    demo_pin = tmp_path / "demo_run" / ".hf_checkpoint_revision.json"
    demo_ckpt = materialize_inference_checkpoint(
        "hf://my-org/custom-cosmos.v2",
        cosmos3_venv=fake_venv,
        revision_pin_file=demo_pin,
    )
    assert Path(demo_ckpt) == snap_dir_b.resolve()
    assert json.loads(demo_pin.read_text(encoding="utf-8"))["revision"] == "rev_b2222222"

    # 4. Existing local directory shaped like org/repo (without hf://) still resolves locally.
    local_org_dir = cwd / "local_org" / "my_ckpt"
    local_org_dir.mkdir(parents=True)
    ckpt_loc, slug_loc = resolve_checkpoint("local_org/my_ckpt", cwd, out_root)
    assert ckpt_loc == str(local_org_dir.resolve())
    assert re.fullmatch(r"my_ckpt-[0-9a-f]{8}", slug_loc)

    # 5. Explicit local prefixes (./, ../, /) and unknown bare names still fail fast (never treated as HF repo IDs).
    for missing in ("./missing_ckpt", "../missing_ckpt", str(tmp_path / "missing_abs")):
        with pytest.raises(RuntimeError, match="Cannot resolve"):
            resolve_checkpoint(missing, cwd, out_root)
    with pytest.raises(FileNotFoundError, match="neither a registered checkpoint name"):
        resolve_checkpoint("Cosmos3-UnknownTypo", cwd, out_root)


def test_ensure_paibench_evaluator_uses_get_checkpoint_sh_with_hf_token_and_structural_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ns = _load_tagged_namespace(monkeypatch, tmp_path)
    eval_root = tmp_path / "physical-ai-bench" / "conditional_generation"
    eval_root.mkdir(parents=True)
    (eval_root / "decord.py").write_text("# stub\n", encoding="utf-8")

    # Pre-seed TWO healthy weights, ONE corrupt weight, ONE HF resumable .cache/*.incomplete, and ONE stray partial.
    healthy_sam2 = eval_root / "checkpoint" / "sam2" / "sam2_hiera_large.pt"
    healthy_vda = eval_root / "checkpoint" / "video_depth_anything" / "video_depth_anything_vits.pth"
    _write_fake_zip_weight(healthy_sam2, min_bytes=1_050_000)
    _write_fake_zip_weight(healthy_vda, min_bytes=1_060_000)
    sam2_orig_bytes = healthy_sam2.read_bytes()
    vda_orig_bytes = healthy_vda.read_bytes()

    corrupt_dover = eval_root / "checkpoint" / "DOVER" / "DOVER.pth"
    corrupt_dover.parent.mkdir(parents=True)
    corrupt_dover.write_bytes(b"corrupt")

    hf_resumable = (
        eval_root
        / "checkpoint"
        / "IDEA-Research"
        / "grounding-dino-tiny"
        / ".cache"
        / "huggingface"
        / "download"
        / "model.safetensors.incomplete"
    )
    hf_resumable.parent.mkdir(parents=True)
    hf_resumable.write_bytes(b"resumable-hf-chunk")

    stale_partial = eval_root / "checkpoint" / "sam2" / "sam2_hiera_large.pt.incomplete"
    stale_partial.write_bytes(b"partial")

    eval_venv = tmp_path / "eval_venv"
    _make_fake_torch_python(eval_venv, total_gpus=2)
    _write_executable(eval_venv / "bin" / "torchrun", "#!/usr/bin/env bash\nexit 0\n")

    monkeypatch.setenv("PAIBENCH_EVAL_GIT_COMMIT", "")
    monkeypatch.setenv("PAIBENCH_EVAL_PATCH", "")
    monkeypatch.setenv("SKIP_INSTALL", "1")
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    monkeypatch.setenv("PYTHONPATH", "/drop/me")

    # 1. Failing FIRST get_checkpoint.sh (exits 0 after writing a 0-byte sam2 weight and a brand-new HF .cache
    #    resumable partial, with NO pre-existing live .cache) MUST fail validation, leave healthy live weights
    #    untouched, AND persist the newly created HF resumable .cache into eval_root for the next retry!
    hf_resumable.unlink()
    shutil.rmtree(eval_root / "checkpoint" / "IDEA-Research")
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
mkdir -p checkpoint/sam2 checkpoint/DOVER checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download
: > checkpoint/sam2/sam2_hiera_large.pt
: > checkpoint/DOVER/DOVER.pth
printf '%s' 'fresh-resumable-hf-chunk' > checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download/model.safetensors.incomplete
exit 0
""",
    )
    with pytest.raises(RuntimeError):
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    assert healthy_sam2.read_bytes() == sam2_orig_bytes
    assert healthy_vda.read_bytes() == vda_orig_bytes
    assert hf_resumable.read_bytes() == b"fresh-resumable-hf-chunk"

    # 2. Succeeding get_checkpoint.sh runs inside an isolated staging dir with PAIBENCH_UV_ENV/bin first on PATH,
    #    HF_TOKEN preserved, PYTHONPATH stripped, promotes repaired weights atomically, and never overwrites healthy ones.
    captured_log = tmp_path / "get_ckpt_env.json"
    _write_executable(
        eval_root / "get_checkpoint.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import json, os, pathlib, struct, zipfile
log_p = pathlib.Path({str(captured_log)!r})
root = pathlib.Path.cwd()
log_p.write_text(json.dumps({{
    "cwd": str(root),
    "is_staged_cwd": root.resolve() != pathlib.Path({str(eval_root)!r}).resolve(),
    "path_first": os.environ.get("PATH", "").split(os.pathsep)[0],
    "hf_token": os.environ.get("HF_TOKEN"),
    "pypath": os.environ.get("PYTHONPATH"),
    "hf_resumable_staged": (
        root
        / "checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download/model.safetensors.incomplete"
    ).is_file(),
}}))
for rel, sz in (
    ("checkpoint/sam2/sam2_hiera_large.pt", 1_111_000),
    ("checkpoint/DOVER/DOVER.pth", 1_050_000),
    ("checkpoint/video_depth_anything/video_depth_anything_vits.pth", 1_222_000),
):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", "3\\n")
        zf.writestr("archive/data.pkl", b"\\x80\\x02}}q\\x00.")
        zf.writestr("archive/data/0", b"\\x00" * sz)
gd = root / "checkpoint/IDEA-Research/grounding-dino-tiny"
gd.mkdir(parents=True, exist_ok=True)
for cfg in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json"):
    (gd / cfg).write_text("{{}}", encoding="utf-8")
hdr = json.dumps({{"w": {{"dtype": "F32", "shape": [32], "data_offsets": [0, 128]}}}}).encode("utf-8")
with (gd / "model.safetensors").open("wb") as fh:
    fh.write(struct.pack("<Q", len(hdr)))
    fh.write(hdr)
    fh.write(b"\\x00" * 128)
PY
""",
    )

    got_root, got_venv = ns["ensure_paibench_evaluator"](
        eval_root=eval_root,
        eval_venv=eval_venv,
        allow_download=True,
    )
    assert got_root == eval_root.resolve()
    assert got_venv == eval_venv.resolve()

    meta = json.loads(captured_log.read_text(encoding="utf-8"))
    assert meta["is_staged_cwd"] is True
    assert Path(meta["path_first"]).resolve() == (eval_venv / "bin").resolve()
    assert meta["hf_token"] == "hf_test_secret_token"
    assert meta["pypath"] is None
    assert meta["hf_resumable_staged"] is True
    # Already-healthy weights were preserved in place without replacement; stray partial removed.
    assert healthy_sam2.read_bytes() == sam2_orig_bytes
    assert healthy_vda.read_bytes() == vda_orig_bytes
    assert not stale_partial.exists()

    # 3. A stray .tmp beside otherwise healthy GroundingDINO weights cleans up WITHOUT running get_checkpoint.sh.
    stray_tmp = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny" / "stray.tmp"
    stray_tmp.write_bytes(b"leftover")
    _write_executable(eval_root / "get_checkpoint.sh", "#!/usr/bin/env bash\nexit 99\n")
    ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    assert not stray_tmp.exists()

    # 4. Partial repair succeeds when all REQUIRED artifacts are valid even if get_checkpoint.sh emits non-UTF-8
    #    bytes and exits non-zero on an already-healthy artifact (e.g. HF CLI failing with exit 37).
    dover_live = eval_root / "checkpoint" / "DOVER" / "DOVER.pth"
    gdino_marker = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny" / "model.safetensors"
    gdino_orig_bytes = gdino_marker.read_bytes()
    dover_live.unlink()
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
python3 - <<'PY'
import pathlib, sys, zipfile
for rel, sz in (
    ("checkpoint/sam2/sam2_hiera_large.pt", 1_111_000),
    ("checkpoint/DOVER/DOVER.pth", 1_060_000),
    ("checkpoint/video_depth_anything/video_depth_anything_vits.pth", 1_222_000),
):
    p = pathlib.Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", "3\\n")
        zf.writestr("archive/data.pkl", b"\\x80\\x02}}q\\x00.")
        zf.writestr("archive/data/0", b"\\x00" * sz)
sys.stderr.buffer.write(b"hf download failed: \\xff\\xfe endpoint unreachable\\n")
PY
exit 37
""",
    )
    ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    assert dover_live.is_file()
    assert healthy_sam2.read_bytes() == sam2_orig_bytes
    assert healthy_vda.read_bytes() == vda_orig_bytes
    assert gdino_marker.read_bytes() == gdino_orig_bytes
    assert not list(eval_root.glob(".paibench_ckpt_stage_*"))

    # 5. Even if get_checkpoint.sh exits 0 (no set -e: early wget failed with 503, final hf command succeeded
    #    and flooded >3000 chars of progress), retain BOTH stdout/stderr excerpts AND a full untruncated log file,
    #    and promote NOTHING when any required artifact is missing.
    dover_live.unlink()
    healthy_sam2.unlink()
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
python3 - <<'PY'
import pathlib, sys, zipfile
p = pathlib.Path("checkpoint/DOVER/DOVER.pth")
p.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.writestr("archive/version", "3\\n")
    zf.writestr("archive/data.pkl", b"\\x80\\x02}}q\\x00.")
    zf.writestr("archive/data/0", b"\\x00" * 1_060_000)
sys.stdout.write("stdout: hf fallback ran after wget failure\\n")
sys.stderr.write("wget sam2 failed: 503 Service Unavailable\\n")
sys.stderr.write("P" * 1200 + "\\nMIDDLE_DIAGNOSTIC_TOKEN\\n" + "Q" * 2000 + "\\n")
PY
exit 0
""",
    )
    with pytest.raises(RuntimeError) as exc_info:
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    err_msg = str(exc_info.value)
    assert "503 Service Unavailable" in err_msg
    assert "stdout: hf fallback ran after wget failure" in err_msg
    assert "sam2_hiera_large.pt" in err_msg
    assert "full log: " in err_msg
    log_path_str = err_msg.split("full log: ", 1)[1].split(";", 1)[0].split(").", 1)[0].strip()
    full_log_path = Path(log_path_str)
    assert full_log_path.is_file()
    full_log_text = full_log_path.read_text(encoding="utf-8")
    assert "503 Service Unavailable" in full_log_text
    assert "MIDDLE_DIAGNOSTIC_TOKEN" in full_log_text
    assert "stdout: hf fallback ran after wget failure" in full_log_text
    # Neither missing weight was promoted; untouched healthy artifacts remain intact.
    assert not dover_live.exists()
    assert not healthy_sam2.exists()
    assert healthy_vda.read_bytes() == vda_orig_bytes
    assert gdino_marker.read_bytes() == gdino_orig_bytes

    # 6. Promotion failure on a later weight rolls back earlier promoted weights cleanly (atomic set repair),
    #    and a rollback failure on one artifact (e.g. GroundingDINO) still rolls back earlier promoted ZIPs
    #    and reports BOTH the original failure and the rollback error.
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
python3 - <<'PY'
import json, pathlib, struct, zipfile
for rel, sz in (
    ("checkpoint/sam2/sam2_hiera_large.pt", 1_111_000),
    ("checkpoint/DOVER/DOVER.pth", 1_060_000),
):
    p = pathlib.Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", "3\\n")
        zf.writestr("archive/data.pkl", b"\\x80\\x02}}q\\x00.")
        zf.writestr("archive/data/0", b"\\x00" * sz)
gd = pathlib.Path("checkpoint/IDEA-Research/grounding-dino-tiny")
gd.mkdir(parents=True, exist_ok=True)
for cfg in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json"):
    (gd / cfg).write_text("{}", encoding="utf-8")
hdr = json.dumps({"w": {"dtype": "F32", "shape": [32], "data_offsets": [0, 128]}}).encode("utf-8")
with (gd / "model.safetensors").open("wb") as fh:
    fh.write(struct.pack("<Q", len(hdr)))
    fh.write(hdr)
    fh.write(b"\\x00" * 128)
PY
exit 0
""",
    )
    real_replace = os.replace

    def _fail_on_dover(src, dst):
        if Path(dst).name == "DOVER.pth" and not Path(src).name.startswith(".DOVER"):
            raise OSError("simulated rename failure on DOVER.pth")
        return real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(ns["os"], "replace", _fail_on_dover)
        with pytest.raises(OSError, match="simulated rename failure on DOVER.pth"):
            ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    # SAM2 promotion was rolled back when DOVER promotion failed!
    assert not healthy_sam2.exists()
    assert not dover_live.exists()

    # Corrupt live GroundingDINO so all 3 (SAM2, DOVER, GroundingDINO) need promotion; fail BOTH
    # GroundingDINO promotion AND GroundingDINO backup restore -> SAM2 & DOVER must STILL roll back!
    live_gdino_dir = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny"
    (live_gdino_dir / "model.safetensors").write_bytes(b"corrupt")

    def _fail_gdino_promote_and_restore(src, dst):
        if Path(dst).name == "grounding-dino-tiny":
            if Path(src).name.startswith(".grounding-dino-tiny.old_"):
                raise PermissionError("simulated gdino restore failure")
            raise PermissionError("simulated gdino promote failure")
        return real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(ns["os"], "replace", _fail_gdino_promote_and_restore)
        with pytest.raises(RuntimeError) as rb_exc:
            ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    rb_msg = str(rb_exc.value)
    assert "simulated gdino promote failure" in rb_msg
    assert "simulated gdino restore failure" in rb_msg
    assert not healthy_sam2.exists()
    assert not dover_live.exists()

    # 7. Restore sam2, place a stray regular file at live_gdino, and verify failed download retains exit-37
    #    diagnostic, does NOT crash with FileExistsError, and preserves + reports the staged HF .cache.
    healthy_sam2.write_bytes(sam2_orig_bytes)
    shutil.rmtree(eval_root / "checkpoint" / "IDEA-Research")
    (eval_root / "checkpoint" / "IDEA-Research").mkdir(parents=True, exist_ok=True)
    live_gdino_file = eval_root / "checkpoint" / "IDEA-Research" / "grounding-dino-tiny"
    live_gdino_file.write_bytes(b"stray-file-blocking-dir")
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
mkdir -p checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download
printf '%s' 'partial-after-37' > checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download/model.safetensors.incomplete
echo "hf download failed with 37" >&2
exit 37
""",
    )
    with pytest.raises(RuntimeError, match="status 37") as gdino_file_exc:
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    gdino_file_msg = str(gdino_file_exc.value)
    assert "hf download failed with 37" in gdino_file_msg
    assert "retained staged HF cache at " in gdino_file_msg
    retained_cache_1 = Path(gdino_file_msg.split("retained staged HF cache at ", 1)[1].split(" (", 1)[0])
    assert (retained_cache_1 / "huggingface" / "download" / "model.safetensors.incomplete").read_bytes() == (
        b"partial-after-37"
    )
    assert live_gdino_file.is_file()

    # 8. Regular file blocking live_gdino/.cache ALSO retains staged resume data and reports its path.
    live_gdino_file.unlink()
    live_gdino_dir.mkdir(parents=True, exist_ok=True)
    live_cache_file = live_gdino_dir / ".cache"
    live_cache_file.write_bytes(b"regular-file-at-cache")
    with pytest.raises(RuntimeError, match="status 37") as cache_file_exc:
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    cache_file_msg = str(cache_file_exc.value)
    assert "hf download failed with 37" in cache_file_msg
    assert "retained staged HF cache at " in cache_file_msg
    retained_cache_2 = Path(cache_file_msg.split("retained staged HF cache at ", 1)[1].split(" (", 1)[0])
    assert (retained_cache_2 / "huggingface" / "download" / "model.safetensors.incomplete").read_bytes() == (
        b"partial-after-37"
    )
    assert live_cache_file.read_bytes() == b"regular-file-at-cache"
    live_cache_file.unlink()

    # 9. Unreadable staged .cache (chmod 000) does NOT mask exit 37 with PermissionError and retains cache.
    if os.geteuid() != 0:
        _write_executable(
            eval_root / "get_checkpoint.sh",
            """#!/usr/bin/env bash
mkdir -p checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface
printf '%s' 'locked-partial' > checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/part
chmod 000 checkpoint/IDEA-Research/grounding-dino-tiny/.cache
echo "hf download failed with 37" >&2
exit 37
""",
        )
        retained_cache_3: Path | None = None
        try:
            with pytest.raises(RuntimeError, match="status 37") as unreadable_cache_exc:
                ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
            unreadable_msg = str(unreadable_cache_exc.value)
            assert "hf download failed with 37" in unreadable_msg
            assert "retained staged HF cache at " in unreadable_msg
            retained_cache_3 = Path(unreadable_msg.split("retained staged HF cache at ", 1)[1].split(" (", 1)[0])
            assert retained_cache_3.exists()
        finally:
            if retained_cache_3 is not None and retained_cache_3.exists():
                os.chmod(retained_cache_3, 0o700)

    # 10. Cross-filesystem EXDEV when seeding live_hf_cache uses atomic os.rename (never shutil.move
    #     copy-then-delete), so even with a non-writable cache subdirectory the intact live cache is
    #     completely untouched and never partially deleted or overwritten on failure.
    shutil.rmtree(live_gdino_dir, ignore_errors=True)
    live_cache_dir = live_gdino_dir / ".cache" / "huggingface"
    live_cache_dir.mkdir(parents=True, exist_ok=True)
    (live_cache_dir / "entry_a.bin").write_bytes(b"entry-a-intact")
    (live_cache_dir / "entry_b.bin").write_bytes(b"entry-b-intact")
    real_os_rename = os.rename

    def _exdev_on_live_cache(src, dst, *args, **kwargs):
        if Path(src) == live_gdino_dir / ".cache":
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_os_rename(src, dst, *args, **kwargs)

    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
mkdir -p checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface
printf '%s' 'new-staged-cache' > checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/staged.part
echo "hf download failed with 37" >&2
exit 37
""",
    )
    with monkeypatch.context() as mp:
        mp.setattr(os, "rename", _exdev_on_live_cache)
        with pytest.raises(RuntimeError, match="status 37") as exdev_exc:
            ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    assert "existing non-empty live cache" in str(exdev_exc.value)
    assert (live_cache_dir / "entry_a.bin").read_bytes() == b"entry-a-intact"
    assert (live_cache_dir / "entry_b.bin").read_bytes() == b"entry-b-intact"

    # 11. Symlinked live_gdino target's .cache is NOT drained into staging on failed download.
    shutil.rmtree(live_gdino_dir, ignore_errors=True)
    symlink_target = tmp_path / "external_gdino_target"
    (symlink_target / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
    (symlink_target / ".cache" / "huggingface" / "keep.part").write_bytes(b"symlink-target-cache")
    live_gdino_dir.symlink_to(symlink_target)
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
echo "hf download failed with 37" >&2
exit 37
""",
    )
    with pytest.raises(RuntimeError, match="status 37"):
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    assert (symlink_target / ".cache" / "huggingface" / "keep.part").read_bytes() == b"symlink-target-cache"
    live_gdino_dir.unlink()

    # 12. Normal missing GroundingDINO with exit 37 retains error AND persists HF .cache into live_gdino.
    _write_executable(
        eval_root / "get_checkpoint.sh",
        """#!/usr/bin/env bash
mkdir -p checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download
printf '%s' 'partial-after-37' > checkpoint/IDEA-Research/grounding-dino-tiny/.cache/huggingface/download/model.safetensors.incomplete
echo "hf download failed with 37" >&2
exit 37
""",
    )
    shutil.rmtree(live_gdino_dir, ignore_errors=True)
    with pytest.raises(RuntimeError, match="status 37") as gdino_exc:
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)
    assert "hf download failed with 37" in str(gdino_exc.value)
    assert hf_resumable.read_bytes() == b"partial-after-37"

    # 13. Missing get_checkpoint.sh fails cleanly when an actual download is required.
    (eval_root / "get_checkpoint.sh").unlink()
    with pytest.raises(FileNotFoundError, match="get_checkpoint.sh"):
        ns["ensure_paibench_evaluator"](eval_root=eval_root, eval_venv=eval_venv, allow_download=True)


def test_cell2_strict_helper_loading_and_eloop_in_fresh_subprocess(tmp_path: Path) -> None:
    """Cell 2 loads paibench_c_helpers strictly from the resolved recipe root with clean sys.path and surfaces ELOOP."""
    nb = _read_notebook()
    cell2_src = _cell_source(nb, 2)
    cell2_script = tmp_path / "run_cell2.py"
    cell2_script.write_text(cell2_src, encoding="utf-8")

    # 1. Relocated layout auto-discovers paibench_c_helpers.py without PAIBENCH_C_ROOT or sys.path injection.
    cosmos = tmp_path / "relocated_cosmos"
    recipe_dir = _populate_relocated_paibench_c(cosmos / "evaluation" / "cosmos3" / "generator" / "paibench_c")
    fw_repo = _make_fake_framework_checkout(cosmos / "packages" / "cosmos-framework")
    docs_dir = cosmos / "docs"
    docs_dir.mkdir(parents=True)
    env_clean = {
        k: v for k, v in os.environ.items() if not k.startswith(("PAIBENCH_C_", "_PAIBENCH_C_", "COSMOS3_", "PYTHON"))
    }
    cache_dir = tmp_path / "cache"
    _write_executable(cache_dir / "bin" / "uv", "#!/usr/bin/env bash\nexit 0\n")
    env_clean["COSMOS3_CACHE_ROOT"] = str(cache_dir)
    env_clean["PAIBENCH_C_OUTPUT_ROOT"] = str(tmp_path / "out")
    res_ok = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import pathlib, runpy; ns = runpy.run_path(pathlib.Path(r'"
            + str(cell2_script)
            + "')); print('RESULT:', ns['PAIBENCH_C_ROOT'], ns['COSMOS3_REPO'])",
        ],
        cwd=docs_dir,
        env=env_clean,
        capture_output=True,
        text=True,
        check=True,
    )
    result_line = [ln for ln in res_ok.stdout.splitlines() if ln.startswith("RESULT:")][-1]
    _, got_recipe, got_fw = result_line.split(" ", 2)
    assert Path(got_recipe) == recipe_dir
    assert Path(got_fw) == fw_repo.resolve()

    # 2. Explicit PAIBENCH_C_ROOT missing sibling paibench_c_helpers.py fails fast (never imports from CWD).
    no_helper_recipe = tmp_path / "recipe_without_helper"
    (no_helper_recipe / "assets").mkdir(parents=True)
    (no_helper_recipe / "specs").mkdir(parents=True)
    (no_helper_recipe / "assets" / "tasks.json").symlink_to(TASKS_JSON_PATH)
    for spec_f in SPECS_DIR_PATH.glob("*.json"):
        (no_helper_recipe / "specs" / spec_f.name).symlink_to(spec_f)
    env_missing = dict(env_clean, PAIBENCH_C_ROOT=str(no_helper_recipe))
    res_missing = subprocess.run(
        [sys.executable, "-I", str(cell2_script)],
        cwd=PAIBENCH_C_DIR,
        env=env_missing,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode != 0
    assert "Missing sibling helper module" in res_missing.stderr

    # 3. Looping PAIBENCH_C_ROOT symlink from an unrelated CWD raises ELOOP RuntimeError (not ModuleNotFoundError).
    loop_a = tmp_path / "cell2_loop_a"
    loop_b = tmp_path / "cell2_loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    unrelated = tmp_path / "unrelated_cwd"
    unrelated.mkdir()
    env_loop = dict(env_clean, PAIBENCH_C_ROOT=str(loop_a))
    res_loop = subprocess.run(
        [sys.executable, "-I", str(cell2_script)],
        cwd=unrelated,
        env=env_loop,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_loop.returncode != 0
    assert "RuntimeError: Cannot resolve PAIBENCH_C_ROOT" in res_loop.stderr
    assert "ModuleNotFoundError" not in res_loop.stderr
