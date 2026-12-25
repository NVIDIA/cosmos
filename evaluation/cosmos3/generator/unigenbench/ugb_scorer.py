# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import os.path as osp
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import yaml
from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import GatewayVLM, split_gateway_url

MANIFEST_VERSION = 1
_HASH_CHUNK_BYTES = 1024 * 1024

EXPLANATION_DICT = {
    "Relationship - Comparison": "Comparison of attributes between two entities",
    "Relationship - Composition": "An entity is composed of one or more other entities",
    "Relationship - Inclusion": "A container contains an entity; the container can also be a plane, e.g., a snake in a painting on a wall",
    "Relationship - Similarity": "Existence of similarities between different entities",
    "Compound - Imagination": "Things that are impossible in real life",
    "Compound - Feature Matching": "Different entities possess different types of attribute features",
    "Attribute - Size": "Assessment of the subject's size, height, length, thickness, width, or tallness/shortness",
    "Attribute - Expression": "Distinguishing expressions from facial actions; expressions must convey a clear emotion",
    "Attribute - Quantity": "Focuses on the challenge of depicting three or more items accurately",
    "Attribute - Material": "Evaluation of different material types and textures",
    "Attribute - Color": "Assessment of different colors",
    "Attribute - Shape": "Assessment of different shapes",
    "Entity Layout - Two-Dimensional Space": "Arrangement and positioning of entities in two-dimensional space",
    "Entity Layout - Three-Dimensional Space": "Arrangement and positioning of entities in three-dimensional space",
    "Action - Full-body (Character/Anthropomorphic)": "Full-body actions by characters or anthropomorphized entities, such as running, diving, breakdancing, swinging, or hanging upside down",
    "Action - Hand (Character/Anthropomorphic)": "Focuses on hand structure—checking if fingers are missing, broken, or distorted",
    "Action - Animal": "Actions performed by animals",
    "Action - Contact Interaction": "Physical interactions between entities",
    "Action - Non-contact Interaction": "For example, two people making eye contact—testing if the model can accurately depict such interactions",
    "Action - State": "A sustained state of an entity, typically expressed with a verb",
    "Grammar - Negation": "Tests the model's understanding of negation grammar",
    "Grammar - Pronoun Reference": "Tests if the model can resolve ambiguous pronoun references correctly",
    "Grammar - Consistency": "Evaluation of shared attributes among entities",
    "World Knowledge": "Covers knowledge of celebrities, architecture, basic domain knowledge, and internet slang. Celebrities with modern copyright risk should be avoided",
    "Style": "Art, painting, photography, design styles, and corresponding artist names",
    "Text Generation": "The text content model needed to accurately generate without any omissions or extra words",
    "Logical Reasoning": "Requires the model to deeply understand the intent and perform reasoning",
}


def load_prompt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


SYSTEM_PROMPT_FILE = osp.join(osp.dirname(osp.abspath(__file__)), "assets", "unigenbench_scorer_prompt.md")
SYSTEM_PROMPT = load_prompt(SYSTEM_PROMPT_FILE)

USER_PROMPT = """{try_verbose}Prompt: 「{prompt}」
Testpoints: {testpoint}

{explanation}

{test_explanation}

Produce the YAML output list using these exact testpoint identifiers, in this exact order:
{output_template}
"""

NED_MATCH_THRESHOLD = 0.1
_KNOWN_TESTPOINTS = {name.lower() for name in EXPLANATION_DICT}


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


def write_json_atomic(path: Path, value: object, *, indent: int = 4) -> None:
    payload = json.dumps(value, indent=indent, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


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


def _collect_protected_scorer_targets(scorer_dir: Path) -> tuple[list[Path], list[Path]]:
    """Collect lexical and symlink-resolved protected scorer subdirectories and files."""
    subtrees: list[Path] = []
    files: list[Path] = []
    pending_roots: list[tuple[Path, bool]] = [(scorer_dir, True)]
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
                if is_primary and current_path == scorer_dir and dname == "outputs":
                    # Keep the outputs slot lexical; never treat outputs itself as a source subtree.
                    continue
                if dname.startswith(".") or dname == "__pycache__":
                    continue
                dpath = current_path / dname
                subtrees.append(dpath)
                if dpath.is_symlink():
                    resolved_target = _resolve_checked_path(dpath, f"protected scorer symlink {dpath}")
                    if resolved_target.is_dir():
                        subtrees.append(resolved_target)
                        pending_roots.append((resolved_target, False))
                    else:
                        files.append(resolved_target)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in filenames:
                if is_primary and current_path == scorer_dir and fname == "outputs":
                    continue
                fpath = current_path / fname
                files.append(fpath)
                if fpath.is_symlink():
                    resolved_target = _resolve_checked_path(fpath, f"protected scorer symlink {fpath}")
                    if resolved_target.is_dir():
                        subtrees.append(resolved_target)
                        pending_roots.append((resolved_target, False))
                    else:
                        files.append(resolved_target)
    return subtrees, files


def validate_output_score_path(
    raw_output_path: Path,
    *,
    prompt_file: Path,
    image_folder: Path,
    samples_todo: list[dict[str, Any]],
) -> Path:
    result_path = _resolve_checked_path(raw_output_path, "--output_score_json")
    if result_path.exists() and result_path.is_dir():
        raise ValueError(f"--output_score_json points to an existing directory: {result_path}")

    scorer_dir = Path(__file__).resolve().parent
    scorer_outputs_dir = scorer_dir / "outputs"
    outputs_dir_usable = not scorer_outputs_dir.is_symlink()
    protected_subtrees, protected_files = _collect_protected_scorer_targets(scorer_dir)

    if (
        result_path == prompt_file
        or _is_relative_to(prompt_file, result_path)
        or (result_path.exists() and os.path.samefile(result_path, prompt_file))
    ):
        raise ValueError(f"--output_score_json ({result_path}) must not alias --benchmark_prompt_json ({prompt_file})")
    if _overlaps_tree(result_path, image_folder):
        raise ValueError(
            f"--output_score_json ({result_path}) must not equal or overlap --image_folder ({image_folder})"
        )
    if result_path == scorer_dir or _is_relative_to(scorer_dir, result_path):
        raise ValueError(
            f"--output_score_json ({result_path}) must not equal or contain UniGenBench scorer directory ({scorer_dir})"
        )
    for subtree in protected_subtrees:
        if _overlaps_tree(result_path, subtree):
            raise ValueError(
                f"--output_score_json ({result_path}) must not overlap protected UniGenBench subtree ({subtree})"
            )
    for protected_file in protected_files:
        if result_path == protected_file or _is_relative_to(protected_file, result_path):
            raise ValueError(
                f"--output_score_json ({result_path}) must not overwrite UniGenBench scorer file ({protected_file})"
            )
        if result_path.exists() and protected_file.exists() and os.path.samefile(result_path, protected_file):
            raise ValueError(f"--output_score_json ({result_path}) aliases UniGenBench scorer file {protected_file}")

    if _is_relative_to(result_path, scorer_dir) and not (
        outputs_dir_usable and result_path != scorer_outputs_dir and _is_relative_to(result_path, scorer_outputs_dir)
    ):
        raise ValueError(
            f"--output_score_json ({result_path}) inside {scorer_dir} must be placed under a real "
            f"{scorer_outputs_dir} directory so UniGenBench scorer files and assets are not overwritten"
        )
    if result_path.exists():
        for sample in samples_todo:
            img_path = Path(sample["image_path"])
            if img_path.exists() and os.path.samefile(result_path, img_path):
                raise ValueError(f"--output_score_json ({result_path}) aliases input image {img_path}")
    return result_path


def build_judge_identity(
    *,
    modelstr: str,
    gateway_url: str,
    judge_deployment: Optional[str] = None,
) -> dict[str, Any]:
    if not isinstance(modelstr, str) or not modelstr.strip():
        raise ValueError("--modelstr must be a non-empty string")
    _, canonical_endpoint, query_map = split_gateway_url(gateway_url)

    deployment: Optional[str] = None
    if judge_deployment is not None:
        if not isinstance(judge_deployment, str) or not judge_deployment.strip():
            raise ValueError("--judge_deployment must not be empty or whitespace")
        deployment = judge_deployment.strip()

    if query_map is not None and deployment is None:
        raise ValueError(
            "--gateway_url contains query parameters, which cannot be persisted safely in run_manifest "
            "and may select distinct backend routes; use a path-based endpoint URL or pass an explicit "
            "non-secret --judge_deployment identifier"
        )

    return {
        "model": modelstr,
        "endpoint": canonical_endpoint,
        "deployment": deployment,
    }


def build_scorer_identity(*, max_retry: int) -> dict[str, Any]:
    script_path = Path(__file__).resolve()
    utils_path = (script_path.parent / "utils.py").resolve()
    if not utils_path.is_file():
        raise FileNotFoundError(f"UniGenBench helper module is missing: {utils_path}")
    rubric_sha256 = canonical_json_sha256(
        {
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": USER_PROMPT,
            "explanation_dict": EXPLANATION_DICT,
            "ned_match_threshold": NED_MATCH_THRESHOLD,
        }
    )
    return {
        "script_sha256": sha256_file(script_path),
        "utils_sha256": sha256_file(utils_path),
        "rubric_sha256": rubric_sha256,
        "max_retry": int(max_retry),
    }


def load_benchmark_rows(prompt_file: Path) -> tuple[str, str, list[dict[str, Any]]]:
    if not prompt_file.is_file():
        raise FileNotFoundError(f"benchmark prompt JSON does not exist: {prompt_file}")
    prompt_bytes = prompt_file.read_bytes()
    prompt_sha256 = sha256_bytes(prompt_bytes)
    benchmark_data = strict_json_loads(prompt_bytes.decode("utf-8"), source=prompt_file)
    if isinstance(benchmark_data, dict) and "benchmark" in benchmark_data:
        schema_kind = "benchmark_dict"
        benchmark_rows = benchmark_data["benchmark"]
    elif isinstance(benchmark_data, list):
        schema_kind = "list"
        benchmark_rows = benchmark_data
    else:
        raise ValueError(f"expected a JSON list or {{'benchmark': [...]}} object in {prompt_file}")
    if not isinstance(benchmark_rows, list) or not benchmark_rows:
        raise ValueError(f"benchmark prompt list in {prompt_file} must be non-empty")
    for idx, row in enumerate(benchmark_rows):
        if not isinstance(row, dict):
            raise ValueError(f"benchmark row {idx} in {prompt_file} must be a JSON object")
    return prompt_sha256, schema_kind, benchmark_rows


def resolve_benchmark_inputs(
    benchmark_rows: list[dict[str, Any]],
    *,
    image_folder: Path,
    extension: str,
) -> tuple[list[dict[str, Any]], int, str]:
    if not image_folder.is_dir():
        raise FileNotFoundError(f"image folder does not exist: {image_folder}")
    if not isinstance(extension, str) or not extension.strip() or "/" in extension or "\\" in extension:
        raise ValueError(f"invalid --extension: {extension!r}")

    samples_todo: list[dict[str, Any]] = []
    missing_images = 0
    image_records: list[tuple[int, str, str, Optional[str]]] = []
    seen_output_keys: dict[str, int] = {}

    for row_idx, row in enumerate(benchmark_rows):
        index = row.get("index") or row.get("id")
        if index is None or str(index).strip() == "":
            raise ValueError(f"benchmark row {row_idx} is missing 'index' or 'id'")
        prompt = row.get("prompt_en") or row.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"benchmark row {row_idx} ({index}) is missing 'prompt_en' or 'prompt'")
        sub_dims = row.get("sub_dims_en") or row.get("sub_dims")
        metadata = ast.literal_eval(sub_dims) if isinstance(sub_dims, str) else sub_dims
        if not isinstance(metadata, dict):
            raise ValueError(f"benchmark row {row_idx} ({index}) has invalid sub_dims metadata")
        testpoints = metadata.get("Testpoints")
        test_descs = metadata.get("Testpoint Description")
        if (
            not isinstance(testpoints, list)
            or not isinstance(test_descs, list)
            or not testpoints
            or len(testpoints) != len(test_descs)
            or any(not isinstance(tp, str) or not tp.strip() for tp in testpoints)
        ):
            raise ValueError(
                f"benchmark row {row_idx} ({index}) must provide non-empty matching 'Testpoints' and 'Testpoint Description' lists"
            )

        image_path = image_folder / f"{index}_0.{extension}"
        if image_path.name in seen_output_keys:
            first_row = seen_output_keys[image_path.name]
            raise ValueError(
                f"duplicate sample output key {image_path.name!r} at benchmark rows {first_row} and {row_idx}"
            )
        seen_output_keys[image_path.name] = row_idx
        if image_path.is_symlink() and not image_path.exists():
            raise FileNotFoundError(f"broken image symlink: {image_path}")
        if not image_path.exists():
            missing_images += 1
            image_records.append((row_idx, str(index), image_path.name, None))
            continue
        if not image_path.is_file():
            raise ValueError(f"expected regular image file, found non-file path: {image_path}")

        img_sha256 = sha256_file(image_path)
        image_records.append((row_idx, str(index), image_path.name, img_sha256))
        samples_todo.append(
            {
                "image_path": image_path,
                "prompt": prompt,
                "metadata": metadata,
                "extension": extension,
                "try_num": 0,
                "expected_sha256": img_sha256,
            }
        )

    return samples_todo, missing_images, canonical_json_sha256(image_records)


def build_run_manifest(
    *,
    prompt_file: Path,
    prompt_sha256: str,
    prompt_schema: str,
    row_count: int,
    image_folder: Path,
    extension: str,
    present_count: int,
    missing_count: int,
    images_sha256: str,
    judge_identity: dict[str, Any],
    scorer_identity: dict[str, Any],
) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "prompt": {
            "path": str(prompt_file),
            "sha256": prompt_sha256,
            "schema": prompt_schema,
            "row_count": row_count,
        },
        "images": {
            "folder": str(image_folder),
            "extension": extension,
            "present_count": present_count,
            "missing_count": missing_count,
            "sha256": images_sha256,
        },
        "judge": judge_identity,
        "scorer": scorer_identity,
    }


def _validate_nonbool_int(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid {label} in cached score payload: {value!r}")
    return value


def _validate_unit_accuracy(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid {label} in cached score payload: {value!r}")
    acc = float(value)
    if not math.isfinite(acc) or acc < 0.0 or acc > 1.0:
        raise ValueError(f"out-of-range {label} in cached score payload: {value!r}")
    return acc


def _parse_breakdown_str_list(raw: object, *, label: str) -> list[str]:
    if not isinstance(raw, str):
        raise ValueError(f"invalid {label} in cached breakdown: expected string representation of list")
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(f"malformed {label} in cached breakdown: {exc}") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"invalid {label} in cached breakdown: expected list of strings")
    return parsed


def _parse_breakdown_bool_list(raw: object, *, label: str) -> list[bool]:
    if not isinstance(raw, str):
        raise ValueError(f"invalid {label} in cached breakdown: expected string representation of bool list")
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(f"malformed {label} in cached breakdown: {exc}") from exc
    if not isinstance(parsed, list) or not all(type(item) is bool for item in parsed):
        raise ValueError(f"invalid {label} in cached breakdown: expected list of booleans")
    return parsed


def _validate_breakdown_entries(
    breakdown: object,
    *,
    source: Path | str,
    expected_samples: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    if not isinstance(breakdown, dict):
        raise ValueError(f"score payload in {source} is missing 'breakdown' object")

    expected_by_name: Optional[dict[str, list[str]]] = None
    if expected_samples is not None:
        expected_by_name = {
            osp.basename(sample["image_path"]): list(sample["metadata"]["Testpoints"]) for sample in expected_samples
        }

    for name, entry in breakdown.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid sample key {name!r} in cached breakdown of {source}")
        if expected_by_name is not None and name not in expected_by_name:
            raise ValueError(f"unexpected sample key {name!r} in cached breakdown of {source}")
        if not isinstance(entry, dict):
            raise ValueError(f"cached breakdown entry for {name!r} in {source} must be a JSON object")
        testpoints = _parse_breakdown_str_list(entry.get("testpoints"), label=f"breakdown[{name!r}].testpoints")
        if not testpoints or any(not tp.strip() for tp in testpoints):
            raise ValueError(f"cached breakdown[{name!r}].testpoints in {source} must be non-empty strings")
        if expected_by_name is not None and testpoints != expected_by_name[name]:
            raise ValueError(
                f"cached breakdown[{name!r}].testpoints in {source} disagree with benchmark prompt testpoints"
            )
        verdicts = _parse_breakdown_bool_list(entry.get("verdicts"), label=f"breakdown[{name!r}].verdicts")
        if len(verdicts) != len(testpoints):
            raise ValueError(
                f"cached breakdown[{name!r}] has {len(verdicts)} verdict(s) for {len(testpoints)} testpoint(s) in {source}"
            )
        analyses = _parse_breakdown_str_list(entry.get("analyses"), label=f"breakdown[{name!r}].analyses")
        if len(analyses) != len(testpoints):
            raise ValueError(
                f"cached breakdown[{name!r}] has {len(analyses)} analysis entry(ies) for {len(testpoints)} testpoint(s) in {source}"
            )
        if not isinstance(entry.get("raw_output"), str):
            raise ValueError(f"cached breakdown[{name!r}].raw_output in {source} must be a string")

    return breakdown


def validate_score_payload(
    payload: object,
    *,
    source: Path | str,
    expected_manifest: Optional[dict[str, Any]] = None,
    expected_samples: Optional[list[dict[str, Any]]] = None,
) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"score payload in {source} must be a JSON object")
    if not isinstance(payload.get("judge_model"), str) or not payload["judge_model"].strip():
        raise ValueError(f"score payload in {source} is missing 'judge_model'")

    success_count = payload.get("success_count")
    if not isinstance(success_count, str) or not success_count.strip():
        raise ValueError(f"score payload in {source} is missing 'success_count'")
    match = re.fullmatch(r"(\d+)/(\d+)", success_count.strip())
    if match is None:
        raise ValueError(f"invalid success_count {success_count!r} in {source}; expected '<scored>/<total>'")
    reported_scored, reported_total = int(match.group(1)), int(match.group(2))

    breakdown = _validate_breakdown_entries(
        payload.get("breakdown"),
        source=source,
        expected_samples=expected_samples,
    )
    if reported_scored != len(breakdown):
        raise ValueError(
            f"cached success_count {success_count!r} disagrees with breakdown size {len(breakdown)} in {source}"
        )
    if reported_scored > reported_total:
        raise ValueError(f"cached success_count {success_count!r} has scored > total in {source}")
    if expected_manifest is not None:
        expected_present = expected_manifest["images"]["present_count"]
        if reported_total != expected_present:
            raise ValueError(
                f"cached success_count total {reported_total} disagrees with expected present_count {expected_present} in {source}"
            )

    orig_breakdown, phi_breakdown = split_score_breakdown_by_prefix(breakdown)
    recomputed_stats = {
        "orig": compute_final_metrics(orig_breakdown, verbose=False),
        "phi": compute_final_metrics(phi_breakdown, verbose=False),
        "all": compute_final_metrics(breakdown, verbose=False),
    }

    stats = payload.get("stats")
    if not isinstance(stats, dict):
        raise ValueError(f"score payload in {source} is missing 'stats' object")
    for split in ("orig", "phi", "all"):
        split_stats = stats.get(split)
        if not isinstance(split_stats, dict):
            raise ValueError(f"score payload in {source} is missing stats[{split!r}]")
        expected_split = recomputed_stats[split]
        overall_acc = _validate_unit_accuracy(
            split_stats.get("overall_accuracy"),
            label=f"stats.{split}.overall_accuracy",
        )
        correct = _validate_nonbool_int(split_stats.get("total_correct"), label=f"stats.{split}.total_correct")
        total = _validate_nonbool_int(split_stats.get("total_count"), label=f"stats.{split}.total_count")
        if correct > total:
            raise ValueError(f"stats.{split}.total_correct ({correct}) > total_count ({total}) in {source}")
        if correct != expected_split["total_correct"] or total != expected_split["total_count"]:
            raise ValueError(
                f"stats.{split} totals ({correct}/{total}) disagree with breakdown "
                f"({expected_split['total_correct']}/{expected_split['total_count']}) in {source}"
            )
        if not math.isclose(overall_acc, expected_split["overall_accuracy"], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"stats.{split}.overall_accuracy ({overall_acc}) disagrees with breakdown "
                f"({expected_split['overall_accuracy']}) in {source}"
            )
        for dim_group in ("big_class_stats", "small_class_stats"):
            group_map = split_stats.get(dim_group)
            if not isinstance(group_map, dict):
                raise ValueError(f"score payload in {source} is missing stats.{split}.{dim_group}")
            expected_group = expected_split[dim_group]
            if set(group_map.keys()) != set(expected_group.keys()):
                raise ValueError(
                    f"stats.{split}.{dim_group} keys disagree with breakdown in {source}"
                )
            for dim_name, dim_stat in group_map.items():
                if not isinstance(dim_stat, dict):
                    raise ValueError(f"invalid entry stats.{split}.{dim_group}[{dim_name!r}] in {source}")
                dim_correct = _validate_nonbool_int(
                    dim_stat.get("correct"),
                    label=f"stats.{split}.{dim_group}[{dim_name!r}].correct",
                )
                dim_total = _validate_nonbool_int(
                    dim_stat.get("total"),
                    label=f"stats.{split}.{dim_group}[{dim_name!r}].total",
                )
                if dim_correct > dim_total:
                    raise ValueError(
                        f"stats.{split}.{dim_group}[{dim_name!r}] has correct ({dim_correct}) > total ({dim_total})"
                    )
                dim_acc = _validate_unit_accuracy(
                    dim_stat.get("accuracy"),
                    label=f"stats.{split}.{dim_group}[{dim_name!r}].accuracy",
                )
                exp_dim = expected_group[dim_name]
                if dim_correct != exp_dim["correct"] or dim_total != exp_dim["total"]:
                    raise ValueError(
                        f"stats.{split}.{dim_group}[{dim_name!r}] counts ({dim_correct}/{dim_total}) "
                        f"disagree with breakdown ({exp_dim['correct']}/{exp_dim['total']}) in {source}"
                    )
                if not math.isclose(dim_acc, exp_dim["accuracy"], rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(
                        f"stats.{split}.{dim_group}[{dim_name!r}].accuracy ({dim_acc}) "
                        f"disagrees with breakdown ({exp_dim['accuracy']}) in {source}"
                    )


def validate_cached_result(
    existing: object,
    expected_manifest: dict[str, Any],
    *,
    result_path: Path,
    expected_samples: Optional[list[dict[str, Any]]] = None,
) -> None:
    if not isinstance(existing, dict):
        raise ValueError(
            f"existing result at {result_path} is not a JSON object; "
            "pass --overwrite or choose a new --output_score_json"
        )
    saved_manifest = existing.get("run_manifest")
    if not isinstance(saved_manifest, dict):
        raise ValueError(
            f"existing result at {result_path} is missing 'run_manifest'; refusing to reuse unverified scores "
            "(pass --overwrite, delete the legacy file, or choose a new --output_score_json)"
        )
    mismatches: list[str] = []
    if saved_manifest.get("manifest_version") != expected_manifest["manifest_version"]:
        mismatches.append("manifest_version")
    for section in ("prompt", "images", "judge", "scorer"):
        if saved_manifest.get(section) != expected_manifest[section]:
            mismatches.append(section)
    if existing.get("judge_model") != expected_manifest["judge"]["model"] and "judge" not in mismatches:
        mismatches.append("judge")
    if mismatches:
        raise ValueError(
            f"existing result at {result_path} does not match requested run "
            f"(mismatched: {', '.join(mismatches)}); "
            "choose a new --output_score_json or pass --overwrite to recompute"
        )
    validate_score_payload(
        existing,
        source=result_path,
        expected_manifest=expected_manifest,
        expected_samples=expected_samples,
    )


def compute_ned(a: str, b: str) -> float:
    return 1.0 - difflib.SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def yaml_dq(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f'"{escaped}"'


_FENCE_RE = re.compile(r"```\s*([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def strip_yaml_fence(raw: str) -> str:
    s = raw.strip()
    matches = _FENCE_RE.findall(s)
    if matches:
        yaml_blocks = [content for tag, content in matches if tag.lower() in ("yaml", "yml")]
        if yaml_blocks:
            return max(yaml_blocks, key=len).strip()
        return max((content for _, content in matches), key=len).strip()
    list_start = re.search(r"(?m)^\s*- ", s)
    if list_start:
        return s[list_start.start() :].strip()
    return s


def load_yaml_list(raw: str) -> Optional[list]:
    try:
        data = yaml.safe_load(strip_yaml_fence(raw))
    except yaml.YAMLError:
        return None
    if not isinstance(data, list):
        return None
    return data


def coerce_verdict(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        if v == 1:
            return True
        if v == 0:
            return False
        return None
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "yes", "y", "1", "pass", "passed", "satisfied"):
            return True
        if low in ("false", "no", "n", "0", "fail", "failed", "unsatisfied"):
            return False
    return None


def normalize_item_keys(item: dict) -> dict:
    return {k.strip().lower(): v for k, v in item.items() if isinstance(k, str)}


def build_output_template(testpoints: list[str]) -> str:
    lines = []
    for p in testpoints:
        lines.append(f"- testpoint: {yaml_dq(p)}")
        lines.append('  analysis: "<your analysis>"')
        lines.append("  verdict: <true or false>")
    return "\n".join(lines)


def build_request(vlm: GatewayVLM, sample: dict, try_cnt: int = 0) -> Optional[dict[str, Any]]:
    metadata = sample["metadata"]
    testpoints = metadata["Testpoints"]
    test_descs = metadata["Testpoint Description"]

    for point in testpoints:
        if point not in EXPLANATION_DICT:
            print(f"Unknown testpoint: {point}")
            return None

    explanation = "Testpoint Definitions:「\n" + "\n".join(f"{p}: {EXPLANATION_DICT[p]}" for p in testpoints) + "\n」"
    test_explanation = (
        "Testpoint Descriptions:「\n" + "\n".join(f"{p}: {test_descs[i]}" for i, p in enumerate(testpoints)) + "\n」"
    )

    user_text = USER_PROMPT.format(
        try_verbose="" if try_cnt == 0 else f"[This is try {try_cnt}] ",
        prompt=sample["prompt"],
        testpoint=testpoints,
        explanation=explanation,
        test_explanation=test_explanation,
        output_template=build_output_template(testpoints),
    )

    return vlm.build_request(
        system_prompt=SYSTEM_PROMPT,
        content_prompt=user_text,
        image_bytes=sample["image_bytes"],
        image_fmt=sample.get("extension", "png"),
        temperature=0.1,
        max_tokens=8192,
    )


def parse_vlm_response(text: str, testpoints: list[str]) -> Optional[tuple[list[str], list[bool]]]:
    items = load_yaml_list(text)
    if items is None:
        print("parse_vlm_response: response is not a valid YAML list.")
        return None
    if len(items) != len(testpoints):
        print(f"parse_vlm_response: expected {len(testpoints)} items, got {len(items)}.")
        return None

    analyses: list[str] = []
    verdicts: list[bool] = []
    for expected, raw_item in zip(testpoints, items):
        if not isinstance(raw_item, dict):
            print("parse_vlm_response: item is not a YAML mapping.")
            return None
        item = normalize_item_keys(raw_item)
        tp = item.get("testpoint")
        analysis = item.get("analysis")
        verdict = coerce_verdict(item.get("verdict"))

        if verdict is None:
            print(f"parse_vlm_response: 'verdict' must be true or false, got {item.get('verdict')!r}.")
            return None

        if tp is None:
            tp = expected
        elif not isinstance(tp, str):
            print(f"parse_vlm_response: 'testpoint' must be a string, got {tp!r}.")
            return None

        if analysis is None:
            analysis = ""
        elif not isinstance(analysis, str):
            analysis = str(analysis)

        ned = compute_ned(tp, expected)
        # A different rubric label is not a typo, even when its spelling is similar.
        other_label = ned > 0 and tp.strip().lower() in _KNOWN_TESTPOINTS
        if other_label or ned > NED_MATCH_THRESHOLD:
            print(f"parse_vlm_response: testpoint mismatch '{expected}' vs '{tp}' (NED={ned:.2f}).")
            return None

        analyses.append(analysis.strip())
        verdicts.append(verdict)
    return analyses, verdicts


def compute_final_metrics(score_breakdown: dict, verbose: bool = True) -> dict:
    big_class_stats = defaultdict(lambda: [0, 0])
    small_class_stats = defaultdict(lambda: [0, 0])

    for name, result in score_breakdown.items():
        if result is None:
            if verbose:
                print(f"Skipping {name}: no result")
            continue
        testpoints = ast.literal_eval(result["testpoints"])
        verdicts = ast.literal_eval(result["verdicts"])

        for testpoint, verdict in zip(testpoints, verdicts):
            big_class = testpoint.split("-", 1)[0].strip() if "-" in testpoint else testpoint.strip()
            small_class = testpoint.strip()
            big_class_stats[big_class][1] += 1
            small_class_stats[small_class][1] += 1
            if verdict is True:
                big_class_stats[big_class][0] += 1
                small_class_stats[small_class][0] += 1

    total_correct = sum(s[0] for s in small_class_stats.values())
    total_count = sum(s[1] for s in small_class_stats.values())

    def _to_stat(v):
        return {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1] if v[1] > 0 else 0}

    return {
        "overall_accuracy": total_correct / total_count if total_count > 0 else 0,
        "total_correct": total_correct,
        "total_count": total_count,
        "big_class_stats": {k: _to_stat(v) for k, v in big_class_stats.items()},
        "small_class_stats": {k: _to_stat(v) for k, v in small_class_stats.items()},
    }


def format_statistics(label: str, stats: dict) -> str:
    lines = [
        f"[{label}] Overall Statistics:",
        f"  - Overall Accuracy: {stats['overall_accuracy']:.2%} ({stats['total_correct']}/{stats['total_count']})",
        f"  - Primary Dimensions: {len(stats['big_class_stats'])}",
        f"  - Sub-Dimensions: {len(stats['small_class_stats'])}",
        "",
    ]

    big_data = [
        [k, v["correct"], v["total"], f"{v['accuracy']:.2%}"] for k, v in sorted(stats["big_class_stats"].items())
    ]
    lines += [
        "Primary Dimensions:",
        tabulate(big_data, headers=["Primary Dimension", "Correct", "Total", "Accuracy"], tablefmt="github"),
        "",
    ]

    small_data = [
        [k, v["correct"], v["total"], f"{v['accuracy']:.2%}"] for k, v in sorted(stats["small_class_stats"].items())
    ]
    lines += [
        "Sub-Dimensions:",
        tabulate(small_data, headers=["Sub-Dimension", "Correct", "Total", "Accuracy"], tablefmt="github"),
        "",
    ]

    return "\n".join(lines)


def split_score_breakdown_by_prefix(score_breakdown: dict) -> tuple[dict, dict]:
    orig, phi = {}, {}
    for key, value in score_breakdown.items():
        if key.startswith("orig"):
            orig[key] = value
        elif key.startswith("phi"):
            phi[key] = value
        else:
            print(f"Unknown prefix for image key: {key}, skipping")
    return orig, phi


def print_stats_from_json(score_final: dict, input_folder: str, result_path: str) -> None:
    stats = score_final["stats"]
    success_count = score_final.get("success_count", "N/A")
    score_text = "\n".join(
        [
            "=" * 60,
            "Summary:",
            f"Success: {success_count}",
            f"all: {stats['all']['overall_accuracy']:.2%} orig: {stats['orig']['overall_accuracy']:.2%} phi: {stats['phi']['overall_accuracy']:.2%}",
            f"Input folder:  {input_folder}",
            f"Result file:   {result_path}",
            "=" * 60,
        ]
    )
    score_breakdown_text = "\n".join(
        [
            "=" * 60,
            format_statistics("orig", stats["orig"]),
            "=" * 60,
            format_statistics("phi", stats["phi"]),
            "=" * 60,
            format_statistics("all", stats["all"]),
            "=" * 60,
        ]
    )
    print(f"\n{score_breakdown_text}")
    print(f"\n{score_text}")


def _read_verified_image_bytes(sample: dict[str, Any]) -> bytes:
    image_path = Path(sample["image_path"])
    try:
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"failed to read input image during scoring: {image_path}: {exc}") from exc
    actual_sha256 = sha256_bytes(image_bytes)
    if actual_sha256 != sample["expected_sha256"]:
        raise RuntimeError(
            f"input image changed during scoring: {image_path} "
            f"(expected sha256={sample['expected_sha256']}, got {actual_sha256})"
        )
    return image_bytes


def main() -> None:
    args = parse_arguments()

    if args.max_retry < 1:
        raise ValueError("--max_retry must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1")
    if args.num_concurrency < 1:
        raise ValueError("--num_concurrency must be at least 1")

    image_folder = _resolve_checked_path(Path(args.image_folder), "--image_folder")
    prompt_file = _resolve_checked_path(Path(args.benchmark_prompt_json), "--benchmark_prompt_json")

    judge_identity = build_judge_identity(
        modelstr=args.modelstr,
        gateway_url=args.gateway_url,
        judge_deployment=args.judge_deployment,
    )
    scorer_identity = build_scorer_identity(max_retry=args.max_retry)
    prompt_sha256, prompt_schema, benchmark_rows = load_benchmark_rows(prompt_file)
    samples_todo, missing_images, images_sha256 = resolve_benchmark_inputs(
        benchmark_rows,
        image_folder=image_folder,
        extension=args.extension,
    )
    result_path = validate_output_score_path(
        Path(args.output_score_json),
        prompt_file=prompt_file,
        image_folder=image_folder,
        samples_todo=samples_todo,
    )
    samples_total = len(samples_todo)

    expected_manifest = build_run_manifest(
        prompt_file=prompt_file,
        prompt_sha256=prompt_sha256,
        prompt_schema=prompt_schema,
        row_count=len(benchmark_rows),
        image_folder=image_folder,
        extension=args.extension,
        present_count=samples_total,
        missing_count=missing_images,
        images_sha256=images_sha256,
        judge_identity=judge_identity,
        scorer_identity=scorer_identity,
    )

    params_rows = [
        ("IMAGE_FOLDER", image_folder),
        ("BENCHMARK_PROMPT_JSON", prompt_file),
        ("MODELSTR", args.modelstr),
        ("GATEWAY_ENDPOINT", judge_identity["endpoint"]),
    ]
    if judge_identity["deployment"] is not None:
        params_rows.append(("JUDGE_DEPLOYMENT", judge_identity["deployment"]))
    params_rows.append(("OUTPUT_SCORE_JSON", result_path))
    params_disp = tabulate(params_rows, tablefmt="simple")
    print(f"\nParams:\n{params_disp}")

    if result_path.exists() and not args.overwrite:
        existing = strict_json_loads(result_path.read_text(encoding="utf-8"), source=result_path)
        validate_cached_result(
            existing,
            expected_manifest,
            result_path=result_path,
            expected_samples=samples_todo,
        )
        print(f"Found matching existing results at {result_path}, skipping scoring")
        print_stats_from_json(existing, str(image_folder), str(result_path))
        return

    if missing_images:
        print(f"Missing {missing_images} expected image(s) under {image_folder}")
    print(f"Total samples: {samples_total}")

    score_breakdown: dict[str, Any] = {}
    if samples_todo:
        vlm = GatewayVLM(
            gateway_url=args.gateway_url,
            gateway_api=args.gateway_api,
            model_str=args.modelstr,
            num_concurrency=args.num_concurrency,
        )
        try:
            while samples_todo:
                samples_todo = [s for s in samples_todo if s["try_num"] < args.max_retry]
                if not samples_todo:
                    break

                batch = samples_todo[: args.batch_size]
                samples_todo = samples_todo[args.batch_size :]
                print(f"Processing {len(batch)} samples...")

                samples_error = []
                valid_batch = []
                request_list = []
                for si in batch:
                    si["image_bytes"] = _read_verified_image_bytes(si)
                    req = build_request(vlm, si, si["try_num"])
                    if req is None:
                        si.pop("image_bytes", None)
                        si["try_num"] += 1
                        samples_error.append(si)
                    else:
                        valid_batch.append(si)
                        request_list.append(req)

                response_list = vlm.query(request_list, pbar_desc="VLM scoring") if request_list else []

                for si, response in zip(valid_batch, response_list):
                    si.pop("image_bytes", None)
                    name = osp.basename(si["image_path"])
                    testpoints = si["metadata"]["Testpoints"]
                    parsed = parse_vlm_response(response, testpoints) if response else None
                    if parsed is None:
                        si["try_num"] += 1
                        samples_error.append(si)
                    else:
                        if name in score_breakdown:
                            raise RuntimeError(f"duplicate scored sample output key: {name}")
                        analyses, verdicts = parsed
                        score_breakdown[name] = {
                            "testpoints": str(testpoints),
                            "analyses": str(analyses),
                            "verdicts": str(verdicts),
                            "raw_output": response,
                        }

                samples_todo = samples_todo + samples_error
        finally:
            vlm.close()

    score_breakdown = {k: score_breakdown[k] for k in sorted(score_breakdown.keys())}
    orig_breakdown, phi_breakdown = split_score_breakdown_by_prefix(score_breakdown)
    score_final = {
        "run_manifest": expected_manifest,
        "stats": {
            "orig": compute_final_metrics(orig_breakdown),
            "phi": compute_final_metrics(phi_breakdown),
            "all": compute_final_metrics(score_breakdown, verbose=False),
        },
        "judge_model": args.modelstr,
        "success_count": f"{len(score_breakdown)}/{samples_total}",
        "breakdown": score_breakdown,
    }

    write_json_atomic(result_path, score_final, indent=4)
    print_stats_from_json(score_final, str(image_folder), str(result_path))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute unigenbench metric using VLM judge")
    parser.add_argument("--image_folder", type=str, required=True)
    parser.add_argument("--benchmark_prompt_json", type=str, required=True)
    parser.add_argument("--output_score_json", type=str, required=True)
    parser.add_argument("--gateway_url", type=str, required=True)
    parser.add_argument("--gateway_api", type=str, required=True)
    parser.add_argument("--modelstr", type=str, required=True)
    parser.add_argument(
        "--judge_deployment",
        type=str,
        default=None,
        help="Explicit non-secret judge deployment/route identifier; required when --gateway_url contains query parameters",
    )
    parser.add_argument("--extension", type=str, default="png")
    parser.add_argument("--num_concurrency", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1170)
    parser.add_argument("--max_retry", type=int, default=3)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute scores and overwrite --output_score_json when it already exists",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
