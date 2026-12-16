# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Small SAM2 reproducibility checks using the public PAI-Bench-C evaluator.

See README.md for setup and limits. Pickle inputs must come from a trusted source.
This tool never writes to the dataset or changes the evaluator checkout.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import pickle
import pickletools
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_evaluator(root):
    root = Path(root).resolve(strict=True)
    paths = (
        "models/grounded_sam_v2.py",
        "schemas/eff_segmentation.py",
        "benchmark_pipelines/scores/transfer_bench/segmentation_metrics.py",
        "benchmark_pipelines/scores/transfer_bench/sam_pickle_to_mp4.py",
    )
    for path in paths:
        if not (root / path).is_file():
            raise ValueError(f"Incomplete evaluator: missing {path}")
    return root, paths


def evaluator_identity(root):
    root, paths = validate_evaluator(root)
    versions = {}
    for package in ("numpy", "torch", "sam2", "transformers", "pycocotools", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        git_head = commit.stdout.strip() if commit.returncode == 0 else None
    except FileNotFoundError:
        git_head = None
    return {
        "git_head": git_head,
        "source_sha256": {path: sha256(root / path) for path in paths},
        "packages": versions,
        "python": sys.version,
    }


def check_sampler(root):
    """Execute the actual NumPy sampler without importing GPU model dependencies."""
    path = root / "models/grounded_sam_v2.py"
    functions = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "sample_points_from_masks"
    ]
    if len(functions) != 1:
        raise ValueError("Expected exactly one sample_points_from_masks function")
    namespace = {"np": np}
    # Execute only the sampler from the caller-selected, trusted evaluator source.
    try:
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    except NameError as error:
        raise ValueError(
            "Sampler references an unavailable helper; update AST extraction for upstream helper drift"
        ) from error
    sample = namespace["sample_points_from_masks"]
    masks = np.zeros((2, 20, 60), dtype=np.uint8)
    masks[0, 1:3, 45:47] = 1  # Replacement branch: four pixels, ten samples.
    masks[1, 2:12, 30:55] = 1  # No-replacement branch; disjoint X/Y bands.
    outputs = set()
    unchanged = True
    reordered = True
    valid = True
    original_state = np.random.get_state()
    try:
        for seed in range(20):
            np.random.seed(seed)
            before = np.random.get_state()
            points = sample(masks, 10)
            after = np.random.get_state()
            unchanged &= all(np.array_equal(a, b) for a, b in zip(before, after))
            reordered &= np.array_equal(sample(masks[::-1], 10)[::-1], points)
            outputs.add(hashlib.sha256(points.tobytes()).hexdigest())
            valid &= points.shape == (2, 10, 2) and np.isfinite(points).all()
            for mask, coordinates in zip(masks, points):
                xy = coordinates.astype(int)
                valid &= np.array_equal(xy, coordinates)
                valid &= bool((xy >= 0).all() and (xy[:, 0] < 60).all() and (xy[:, 1] < 20).all())
                if valid:
                    valid &= bool(mask[xy[:, 1], xy[:, 0]].all())
            valid &= len(np.unique(points[1], axis=0)) == 10
    except NameError as error:
        raise ValueError(
            "Sampler references an unavailable helper; update AST extraction for upstream helper drift"
        ) from error
    finally:
        np.random.set_state(original_state)
    return {
        "scope": "NumPy point sampling only; no SAM2 inference or official GT comparison",
        "seeds": 20,
        "unique_outputs": len(outputs),
        "global_rng_unchanged": bool(unchanged),
        "mask_order_independent": bool(reordered),
        "valid_points": bool(valid),
        "passed": bool(len(outputs) == 1 and unchanged and reordered and valid),
    }


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Refusing to unpickle arbitrary globals")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Refusing persistent pickle references")


def load_detection_data(path):
    """Accept only basic data opcodes and the exact detection/RLE container schema.

    Reject EXT opcodes before unpickling: cached extension globals can bypass
    Unpickler.find_class. No executable/object-building opcode is permitted.
    """
    allowed = {
        "PROTO",
        "FRAME",
        "STOP",
        "MARK",
        "EMPTY_LIST",
        "LIST",
        "APPEND",
        "APPENDS",
        "EMPTY_DICT",
        "DICT",
        "SETITEM",
        "SETITEMS",
        "EMPTY_TUPLE",
        "TUPLE",
        "TUPLE1",
        "TUPLE2",
        "TUPLE3",
        "NONE",
        "NEWTRUE",
        "NEWFALSE",
        "INT",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG",
        "LONG1",
        "LONG4",
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE8",
        "BINBYTES",
        "SHORT_BINBYTES",
        "BINBYTES8",
        "PUT",
        "BINPUT",
        "LONG_BINPUT",
        "GET",
        "BINGET",
        "LONG_BINGET",
        "MEMOIZE",
    }
    raw = Path(path).read_bytes()
    try:
        last = None
        for opcode, _, position in pickletools.genops(raw):
            if opcode.name not in allowed:
                raise pickle.UnpicklingError(f"Refusing pickle opcode {opcode.name}")
            last = (opcode.name, position)
        if last != ("STOP", len(raw) - 1):
            raise pickle.UnpicklingError("Missing STOP or trailing pickle data")
        data = DataOnlyUnpickler(io.BytesIO(raw)).load()
    except (ValueError, EOFError, IndexError) as error:
        raise pickle.UnpicklingError(f"Malformed detection pickle: {path}") from error
    if not isinstance(data, list):
        raise TypeError("Expected the evaluator's list of SAMV2Detection dictionaries")
    for item in data:
        if type(item) is not dict or set(item) != {"phrase", "segmentation_mask_rle"}:
            raise ValueError(f"Invalid detection dictionary in {path}")
        if type(item["phrase"]) is not str or not item["phrase"].strip():
            raise ValueError(f"Invalid detection phrase in {path}")
        rle = item["segmentation_mask_rle"]
        if type(rle) is not dict or set(rle) != {"data", "mask_shape"}:
            raise ValueError(f"Invalid RLE dictionary in {path}")
        shape = rle["mask_shape"]
        if type(shape) not in (tuple, list) or len(shape) != 3 or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError(f"Expected positive (frames, height, width) mask shape in {path}")
        encoded = rle["data"]
        if type(encoded) is not dict or set(encoded) != {"size", "counts"}:
            raise ValueError(f"Invalid encoded RLE in {path}")
        size = encoded["size"]
        if (
            type(size) not in (tuple, list)
            or any(type(x) is not int for x in size)
            or list(size) != [shape[0] * shape[1] * shape[2], 1]
        ):
            raise ValueError(f"RLE size does not match mask shape in {path}")
        if type(encoded["counts"]) not in (bytes, str) or not encoded["counts"]:
            raise ValueError(f"Invalid RLE counts in {path}")
    return data


def load_detections(path):
    data = load_detection_data(path)
    from schemas.eff_segmentation import SAMV2Detection

    try:
        return [SAMV2Detection.from_dict(item) for item in data]
    except Exception as error:
        raise ValueError(f"Cannot structure SAMV2Detection data from {path}") from error


def mask_records(detections, max_frames=None):
    """Fingerprint full decoded masks in order, independent of pickle/RLE encoding."""
    records = []
    for detection in detections:
        mask = np.ascontiguousarray(detection.segmentation_mask_rle.decode(), dtype=np.bool_)
        if mask.ndim != 3 or any(x <= 0 for x in mask.shape):
            raise ValueError("Expected masks with shape (frames, height, width)")
        if records and list(mask.shape) != records[0]["shape"]:
            raise ValueError("All detections must have the same (frames, height, width)")
        if max_frames is not None and mask.shape[0] < max_frames:
            raise ValueError("A mask has fewer frames than max_frames")
        records.append(
            {
                "phrase": detection.phrase,
                "shape": list(mask.shape),
                "nonzero_pixels": int(np.count_nonzero(mask)),
                "prefix_nonzero_pixels": int(np.count_nonzero(mask[:max_frames])),
                "decoded_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            }
        )
    return records


def compare_masks(official_path, repeat_paths, max_frames):
    from benchmark_pipelines.scores.transfer_bench.segmentation_metrics import (
        calculate_mask_iou_and_recall,
    )

    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if len(repeat_paths) < 2:
        raise ValueError("Supply at least two independently recomputed segmentations")
    paths = [Path(path).resolve(strict=True) for path in repeat_paths]
    official_path = Path(official_path).resolve(strict=True)
    files = [official_path, *paths]
    identities = [(path.stat().st_dev, path.stat().st_ino) for path in files]
    if len(set(identities)) != len(files):
        raise ValueError("Official GT and repeat files must be distinct files, including hard links")
    official = load_detections(official_path)
    official_records = mask_records(official, max_frames)
    runs = []
    for path in paths:
        detections = load_detections(path)
        records = mask_records(detections, max_frames)
        if official_records and records and records[0]["shape"] != official_records[0]["shape"]:
            raise ValueError("Repeat mask shape must match official GT (frames, height, width)")
        if not official or not detections:
            # Same explicit no-detection result as compute_metrics.mask_iou_single_task.
            scores = (0.0, 0.0)
        else:
            scores = calculate_mask_iou_and_recall(official, detections, matching="hungarian", max_frames=max_frames)
        runs.append(
            {
                "file": str(path),
                "file_sha256": sha256(path),
                "masks": records,
                "official_gt_miou": float(scores[0]),
                "official_gt_recall": float(scores[1]),
                "identical_to_official_gt": records == official_records,
            }
        )
    identical = all(run["masks"] == runs[0]["masks"] for run in runs[1:])
    nonempty = any(mask["prefix_nonzero_pixels"] for mask in official_records) and all(
        any(mask["prefix_nonzero_pixels"] for mask in run["masks"]) for run in runs
    )
    return {
        "scope": "Full ordered decoded-mask equality across supplied repeats; official GT metrics on prefix frames",
        "official_gt": {"file": str(official_path), "file_sha256": sha256(official_path), "masks": official_records},
        "matching": "hungarian",
        "max_frames": max_frames,
        "runs": runs,
        "repeats_identical": identical,
        "nonempty": nonempty,
        "passed": identical and nonempty,
        "limits": "File provenance and independent inference are caller responsibilities; no paper parity claim.",
    }


def read_video_shape(video):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        shape = tuple(
            int(capture.get(prop))
            for prop in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        if not capture.isOpened() or any(value <= 0 for value in shape):
            raise ValueError(f"Cannot read source video dimensions: {video}")
        return shape
    finally:
        capture.release()


def recompute(root, video, caption, output):
    """Run only the recipe's SAM stage once; use a new process for each repeat."""
    root, _ = validate_evaluator(root)
    video, caption = (Path(path).resolve(strict=True) for path in (video, caption))
    output = Path(output).absolute()
    for path in (video, caption):
        if not path.is_file():
            raise FileNotFoundError(path)
    if os.path.lexists(output):
        raise FileExistsError(output)
    if not output.parent.is_dir():
        raise FileNotFoundError(f"Output parent directory does not exist: {output.parent}")
    with caption.open(encoding="utf-8") as stream:
        captions = json.load(stream)
    if not isinstance(captions, dict) or len(captions) != 1:
        raise ValueError("Expected the dataset's single-caption JSON object")
    text = next(iter(captions.values()))
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Caption must be a nonempty string")
    weights = root / "checkpoint"
    sam_checkpoint = weights / "sam2/sam2_hiera_large.pt"
    dino_directory = weights / "IDEA-Research/grounding-dino-tiny"
    required = [sam_checkpoint, dino_directory / "config.json", dino_directory / "model.safetensors"]
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        raise FileNotFoundError("Prepare the recipe's SAM2 and GroundingDINO checkpoints before recomputing")
    checkpoints = [sam_checkpoint, *sorted(path for path in dino_directory.rglob("*") if path.is_file())]
    checkpoint_hashes = {str(path.relative_to(weights)): sha256(path) for path in checkpoints}
    input_hashes = {"video_sha256": sha256(video), "caption_sha256": sha256(caption)}
    expected_shape = read_video_shape(video)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SAM2 recompute requires a CUDA evaluator environment")
    cuda_device = torch.cuda.get_device_name()
    # The public model resolves checkpoints relative to the evaluator directory.
    previous = Path.cwd()
    temporary = None
    try:
        # Reserve a writable temporary file before loading models. Publish without
        # overwriting even if another process creates output during inference.
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                os.chdir(root)
                from models.grounded_sam_v2 import GroundedSAMV2

                model = GroundedSAMV2()
                model.setup()
                detections = model.generate_single(str(video), text)
            finally:
                os.chdir(previous)
            records = mask_records(detections)
            if not records or not any(record["nonzero_pixels"] for record in records):
                raise ValueError("SAM2 returned empty segmentation results")
            if records[0]["shape"] != list(expected_shape):
                raise ValueError("SAM2 results do not match the complete source video shape")
            pickle.dump([detection.to_dict() for detection in detections], stream)
            stream.flush()
        # Validate serialization through the same data-only reader before publication.
        load_detection_data(temporary)
        output_hash = sha256(temporary)
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {
        "scope": "One public GroundedSAMV2.setup/generate_single call; no other benchmark stages",
        **input_hashes,
        "checkpoint_sha256": checkpoint_hashes,
        "cuda_device": cuda_device,
        "output": str(output),
        "output_sha256": output_hash,
        "detections": len(detections),
        "passed": bool(detections),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator-root", type=Path, required=True, help="Patched conditional_generation directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sampler", help="CPU-only sampling test; NumPy required")
    compare = commands.add_parser("compare", help="Compare trusted evaluator pickles without loading SAM2")
    compare.add_argument("--official-gt", type=Path, required=True)
    compare.add_argument("--recomputed", type=Path, nargs="+", required=True)
    compare.add_argument("--max-frames", type=int, default=121)
    generate = commands.add_parser("recompute", help="One source clip, one SAM2 run; requires CUDA and checkpoints")
    generate.add_argument("--video", type=Path, required=True)
    generate.add_argument("--caption", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.evaluator_root.resolve(strict=True)
    identity = evaluator_identity(root)
    sys.path.insert(0, str(root))
    # Keep stdout machine-readable even when the real evaluator prints progress.
    with contextlib.redirect_stdout(sys.stderr):
        if args.command == "sampler":
            result = check_sampler(root)
        elif args.command == "compare":
            result = compare_masks(args.official_gt, args.recomputed, args.max_frames)
        else:
            result = recompute(root, args.video, args.caption, args.output)
    result["evaluator"] = identity
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
