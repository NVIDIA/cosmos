# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the real patched sampler, RLE schema, and segmentation scorer on CPU.

Set PAIBENCH_EVAL_ROOT as documented in ../README.md. No SAM2 import or weights
are needed. Synthetic fixtures below are metric controls, not official GT.
"""

import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("PAIBENCH_EVAL_ROOT", "/nonexistent"))
np = pytest.importorskip("numpy")
schema = None
if (ROOT / "benchmark_pipelines").is_dir():
    sys.path.insert(0, str(ROOT))
    try:
        from benchmark_pipelines.scores.transfer_bench import segmentation_metrics  # noqa: F401
        from schemas import eff_segmentation as schema
    except ImportError:
        schema = None
requires_evaluator = pytest.mark.skipif(
    schema is None, reason="Set PAIBENCH_EVAL_ROOT and install CPU scorer dependencies"
)
spec = importlib.util.spec_from_file_location("validation", Path(__file__).parents[1] / "validate_segmentation.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)

SAMPLER = """def sample_points_from_masks(masks, num_points):
    points = []
    for mask in masks:
        indices = np.argwhere(mask == 1)[:, ::-1]
        rng = np.random.default_rng(0)
        selected = rng.choice(len(indices), num_points, replace=len(indices) < num_points)
        points.append(indices[selected])
    return np.array(points, dtype=np.float32)
"""


def make_evaluator(root):
    for path in (
        "models/grounded_sam_v2.py",
        "schemas/eff_segmentation.py",
        "benchmark_pipelines/scores/transfer_bench/segmentation_metrics.py",
        "benchmark_pipelines/scores/transfer_bench/sam_pickle_to_mp4.py",
    ):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(SAMPLER if path.startswith("models") else "# fixture", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "source,match",
    [
        ("x = 1", "exactly one"),
        (SAMPLER.replace("rng.choice", "unknown.choice"), "helper drift"),
        (SAMPLER.replace("num_points):", "num_points=unknown):"), "helper drift"),
    ],
)
def test_sampler_missing_function_or_helper_is_actionable(tmp_path, source, match):
    root = make_evaluator(tmp_path)
    (root / "models/grounded_sam_v2.py").write_text(source)
    with pytest.raises(ValueError, match=match):
        validation.check_sampler(root)


def test_sampler_rejects_xy_swap(tmp_path):
    root = make_evaluator(tmp_path)
    (root / "models/grounded_sam_v2.py").write_text(SAMPLER.replace("[:, ::-1]", ""))
    assert not validation.check_sampler(root)["valid_points"]


@pytest.mark.parametrize("seeded", [True, False])
def test_sampler_cli_portable_without_git_or_assets(tmp_path, seeded):
    import json

    root = make_evaluator(tmp_path)
    if not seeded:
        (root / "models/grounded_sam_v2.py").write_text(
            SAMPLER.replace("rng = np.random.default_rng(0)", "rng = np.random")
        )
    result = subprocess.run(
        [sys.executable, validation.__file__, "--evaluator-root", str(root), "sampler"],
        env={**os.environ, "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if seeded else 1), result.stderr
    report = json.loads(result.stdout)
    assert report["passed"] == seeded
    assert report["evaluator"]["git_head"] is None


def test_identity_rejects_partial_evaluator_before_command(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "check_sampler", lambda root: pytest.fail("command ran before identity validation"))
    with pytest.raises(ValueError, match="Incomplete evaluator"):
        validation.main(["--evaluator-root", str(tmp_path), "sampler"])


@pytest.mark.parametrize("protocol", [4, 5])
def test_data_only_pickle_loads_plain_schema(tmp_path, protocol):
    path = tmp_path / "empty.pkl"
    path.write_bytes(pickle.dumps([], protocol=protocol))
    assert validation.load_detection_data(path) == []


@pytest.mark.parametrize("raw", [pickle.dumps(eval), b"Pexternal\n.", b"\x80\x04)R.", pickle.dumps([]) + b"trailing"])
def test_data_only_pickle_blocks_globals_persistent_reduce_and_trailing(tmp_path, raw):
    path = tmp_path / "bad.pkl"
    path.write_bytes(raw)
    with pytest.raises(pickle.UnpicklingError):
        validation.load_detection_data(path)


@pytest.mark.parametrize("code,opcode,width", [(1, b"\x82", 1), (256, b"\x83", 2), (65536, b"\x84", 4)])
@pytest.mark.parametrize("cached", [False, True])
def test_extension_opcodes_are_blocked_even_when_cached(tmp_path, monkeypatch, code, opcode, width, cached):
    import copyreg

    monkeypatch.setitem(copyreg._inverted_registry, code, ("builtins", "eval"))
    if cached:
        monkeypatch.setitem(copyreg._extension_cache, code, eval)
    else:
        monkeypatch.delitem(copyreg._extension_cache, code, raising=False)
    path = tmp_path / "extension.pkl"
    path.write_bytes(b"\x80\x02" + opcode + code.to_bytes(width, "little") + b".")
    with pytest.raises(pickle.UnpicklingError, match="EXT"):
        validation.load_detection_data(path)


@pytest.mark.parametrize(
    "value,error", [(None, TypeError), ([{}], ValueError), ([{"phrase": 3, "segmentation_mask_rle": {}}], ValueError)]
)
def test_data_only_pickle_rejects_wrong_schema(tmp_path, value, error):
    path = tmp_path / "schema.pkl"
    path.write_bytes(pickle.dumps(value))
    with pytest.raises(error):
        validation.load_detection_data(path)


@pytest.mark.parametrize("shape", [(3, 4), (0, 4, 4), (True, 4, 4), (3, 4, -1)])
def test_invalid_rle_shapes_are_rejected_before_optional_schema_import(tmp_path, shape):
    path = tmp_path / "shape.pkl"
    path.write_bytes(
        pickle.dumps(
            [
                {
                    "phrase": "car",
                    "segmentation_mask_rle": {"data": {"size": [1, 1], "counts": b"0"}, "mask_shape": shape},
                }
            ]
        )
    )
    with pytest.raises(ValueError, match="mask shape"):
        validation.load_detection_data(path)


def test_mask_records_rejects_nonvideo_mask_without_assets():
    import types

    detection = types.SimpleNamespace(segmentation_mask_rle=types.SimpleNamespace(decode=lambda: np.ones((2, 4))))
    with pytest.raises(ValueError, match="frames, height, width"):
        validation.mask_records([detection])


@pytest.mark.parametrize("raw", [b"", b"\x80", b"\x80\x04]"])
def test_malformed_pickle_has_context(tmp_path, raw):
    path = tmp_path / "broken.pkl"
    path.write_bytes(raw)
    with pytest.raises(pickle.UnpicklingError, match="Malformed"):
        validation.load_detection_data(path)


@requires_evaluator
def test_patched_sampler_preserves_rng_and_samples_valid_xy_points():
    before = np.random.get_state()
    assert validation.check_sampler(ROOT)["passed"]
    assert all(np.array_equal(a, b) for a, b in zip(before, np.random.get_state()))


def test_unpatched_sampler_is_a_negative_control(tmp_path):
    # Explicit unseeded control has no dependency on evaluator HEAD or Git layout.
    source = """def sample_points_from_masks(masks, num_points):
    points = []
    for mask in masks:
        indices = np.argwhere(mask == 1)[:, ::-1]
        selected = np.random.choice(len(indices), num_points, replace=len(indices) < num_points)
        points.append(indices[selected])
    return np.array(points, dtype=np.float32)
"""
    (tmp_path / "models").mkdir()
    (tmp_path / "models/grounded_sam_v2.py").write_text(source)
    result = validation.check_sampler(tmp_path)
    assert result["unique_outputs"] > 1
    assert not result["global_rng_unchanged"]
    assert not result["passed"]


def save(path, mask, protocol=pickle.HIGHEST_PROTOCOL):
    if schema is None:
        pytest.skip("Real RLE schema/evaluator dependencies are unavailable")
    data = (
        []
        if mask is None
        else [schema.SAMV2Detection(phrase="car", segmentation_mask_rle=schema.RleMaskSAMv2.encode(mask)).to_dict()]
    )
    with path.open("wb") as stream:
        pickle.dump(data, stream, protocol=protocol)
    return path


@pytest.fixture
def masks(tmp_path):
    mask = np.zeros((3, 8, 9), dtype=np.uint8)
    mask[:, 2:6, 3:7] = 1
    return mask, [save(tmp_path / name, mask) for name in ("official.pkl", "first.pkl", "second.pkl")]


def test_structure_failure_includes_input_path(masks, monkeypatch):
    _, (official, _, _) = masks

    def fail(data):
        raise RuntimeError("schema drift")

    monkeypatch.setattr(schema.SAMV2Detection, "from_dict", fail)
    with pytest.raises(ValueError, match="Cannot structure SAMV2Detection data") as error:
        validation.load_detections(official)
    assert str(official) in str(error.value)


def test_identical_decoded_masks_with_different_pickle_bytes_pass(masks):
    mask, (official, first, second) = masks
    save(second, mask, protocol=4)
    assert validation.sha256(first) != validation.sha256(second)
    result = validation.compare_masks(official, [first, second], 2)
    assert result["passed"]
    assert result["repeats_identical"]
    assert all(run["official_gt_miou"] == run["official_gt_recall"] == 1.0 for run in result["runs"])


def test_change_after_metric_frame_limit_still_fails_repeat_equality(masks):
    mask, (official, first, second) = masks
    mask[2, 0, 0] = 1
    save(second, mask)
    result = validation.compare_masks(official, [first, second], 2)
    # Equal scalar scores cannot establish equal segmentations or stable inference.
    assert all(run["official_gt_miou"] == 1.0 for run in result["runs"])
    assert not result["repeats_identical"]
    assert not result["passed"]


def test_repeated_masks_can_be_stable_but_differ_from_official_gt(masks):
    mask, (official, first, second) = masks
    mask[:, 2, 3] = 0
    save(first, mask)
    save(second, mask)
    result = validation.compare_masks(official, [first, second], 3)
    assert result["passed"]
    assert not any(run["identical_to_official_gt"] for run in result["runs"])
    assert all(0 < run["official_gt_miou"] < 1 for run in result["runs"])


@pytest.mark.parametrize("empty", [None, np.zeros((3, 8, 9), dtype=np.uint8)])
def test_empty_repeats_do_not_establish_success(masks, empty):
    _, (official, first, second) = masks
    save(first, empty)
    save(second, empty)
    result = validation.compare_masks(official, [first, second], 2)
    assert result["repeats_identical"]
    assert not result["nonempty"]
    assert not result["passed"]
    assert all(run["official_gt_miou"] == run["official_gt_recall"] == 0 for run in result["runs"])


@pytest.mark.parametrize("max_frames", [0, -1, 4])
def test_invalid_frame_scope_is_rejected(masks, max_frames):
    _, (official, first, second) = masks
    with pytest.raises(ValueError):
        validation.compare_masks(official, [first, second], max_frames)


@pytest.mark.parametrize("repeat_indices", [[1], [1, 1], [0, 1]])
def test_missing_or_reused_repeat_paths_are_rejected(masks, repeat_indices):
    _, paths = masks
    with pytest.raises(ValueError):
        validation.compare_masks(paths[0], [paths[index] for index in repeat_indices], 2)


def test_hardlinked_input_is_rejected(masks, tmp_path):
    _, (official, first, _) = masks
    linked = tmp_path / "linked.pkl"
    os.link(first, linked)
    with pytest.raises(ValueError, match="distinct files"):
        validation.compare_masks(official, [first, linked], 2)


@pytest.mark.parametrize("shape", [(5, 8, 9), (3, 20, 30)])
def test_wrong_clip_shape_is_rejected(masks, shape):
    _, (official, first, second) = masks
    for path in (first, second):
        save(path, np.ones(shape, dtype=np.uint8))
    with pytest.raises(ValueError, match="match official GT"):
        validation.compare_masks(official, [first, second], 2)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_mixed_shapes_within_any_input_are_rejected(masks, which):
    mask, paths = masks
    data = [
        schema.SAMV2Detection("car", schema.RleMaskSAMv2.encode(item)).to_dict()
        for item in (mask, np.ones((3, 7, 9), dtype=np.uint8))
    ]
    paths[which].write_bytes(pickle.dumps(data))
    with pytest.raises(ValueError, match="same .*height"):
        validation.compare_masks(paths[0], paths[1:], 2)


@pytest.mark.parametrize("which", ["official", "repeats"])
def test_prefix_empty_masks_cannot_pass(masks, which):
    mask, (official, first, second) = masks
    mask[:2] = 0
    for path in [official] if which == "official" else [first, second]:
        save(path, mask)
    result = validation.compare_masks(official, [first, second], 2)
    assert not result["nonempty"] and not result["passed"]


@pytest.mark.parametrize("empty", [None, np.zeros((3, 8, 9), dtype=np.uint8)])
def test_empty_official_gt_cannot_pass(masks, empty):
    _, (official, first, second) = masks
    save(official, empty)
    assert not validation.compare_masks(official, [first, second], 2)["passed"]


@pytest.mark.parametrize("change", ["phrase", "order"])
def test_phrase_and_detection_order_are_part_of_repeat_identity(masks, change):
    mask, (official, first, second) = masks
    data = [schema.SAMV2Detection(phrase, schema.RleMaskSAMv2.encode(mask)).to_dict() for phrase in ("car", "bike")]
    for path in (official, first):
        path.write_bytes(pickle.dumps(data))
    if change == "phrase":
        data[0]["phrase"] = "bus"
    else:
        data.reverse()
    second.write_bytes(pickle.dumps(data))
    assert not validation.compare_masks(official, [first, second], 2)["passed"]


@pytest.fixture
def recompute_case(tmp_path, monkeypatch):
    import types

    root = make_evaluator(tmp_path / "evaluator")
    for relative in (
        "sam2/sam2_hiera_large.pt",
        "IDEA-Research/grounding-dino-tiny/config.json",
        "IDEA-Research/grounding-dino-tiny/model.safetensors",
    ):
        path = root / "checkpoint" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture")
    video, caption, output = (tmp_path / name for name in ("video.mp4", "caption.json", "output.pkl"))
    video.write_bytes(b"test video")
    caption.write_text('{"caption": "dataset caption"}', encoding="utf-8")
    monkeypatch.setattr(validation, "read_video_shape", lambda path: (2, 4, 4))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "test")),
    )

    # No optional assets or model dependencies: stand-in used only for failure paths.
    class Model:
        def setup(self):
            pass

        def generate_single(self, path, text):
            pytest.fail("Expensive model inference should not run")

    monkeypatch.setitem(sys.modules, "models.grounded_sam_v2", types.SimpleNamespace(GroundedSAMV2=Model))
    return root, video, caption, output, Model


@pytest.mark.parametrize("problem", ["video", "caption", "parent", "sam", "dino", "empty_sam", "partial_root"])
def test_recompute_preflight_rejects_missing_inputs_before_inference(recompute_case, problem):
    root, video, caption, output, _ = recompute_case
    if problem in ("video", "caption"):
        (video if problem == "video" else caption).unlink()
    elif problem == "parent":
        output = output.parent / "missing/output.pkl"
    elif problem in ("sam", "empty_sam"):
        sam = root / "checkpoint/sam2/sam2_hiera_large.pt"
        sam.unlink() if problem == "sam" else sam.write_bytes(b"")
    elif problem == "dino":
        (root / "checkpoint/IDEA-Research/grounding-dino-tiny/model.safetensors").unlink()
    else:
        (root / "schemas/eff_segmentation.py").unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        validation.recompute(root, video, caption, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "text", ["{", "{}", '{"a":"x","b":"y"}', '{"caption":""}', '{"caption":"   "}', '{"caption":5}']
)
def test_recompute_rejects_bad_captions_before_inference(recompute_case, text):
    root, video, caption, output, _ = recompute_case
    caption.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        validation.recompute(root, video, caption, output)
    assert not output.exists()


def test_recompute_rejects_cpu_without_model_import(recompute_case, monkeypatch):
    root, video, caption, output, _ = recompute_case
    monkeypatch.setattr(sys.modules["torch"].cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a CUDA"):
        validation.recompute(root, video, caption, output)


@pytest.mark.parametrize("kind", ["file", "dangling_symlink"])
def test_recompute_preserves_existing_output_before_work(recompute_case, kind):
    root, video, caption, output, _ = recompute_case
    if kind == "file":
        output.write_bytes(b"preserve me")
    else:
        output.symlink_to(output.parent / "missing")
    with pytest.raises(FileExistsError):
        validation.recompute(root, video, caption, output)
    assert output.read_bytes() == b"preserve me" if kind == "file" else output.is_symlink()


def test_recompute_unwritable_output_fails_before_model(recompute_case, monkeypatch):
    root, video, caption, output, _ = recompute_case

    def refuse(**kwargs):
        raise PermissionError("Cannot create temporary output")

    monkeypatch.setattr(validation.tempfile, "NamedTemporaryFile", refuse)
    with pytest.raises(PermissionError):
        validation.recompute(root, video, caption, output)
    assert not output.exists()


@pytest.mark.parametrize("failure", ["empty", "zero", "short", "setup", "dump", "race"])
def test_recompute_failure_cleans_temporary_files_and_preserves_existing(recompute_case, monkeypatch, failure):
    import types

    root, video, caption, output, model = recompute_case
    before = Path.cwd()

    def generate(self, path, text):
        if failure == "empty":
            return []
        shape = (1, 4, 4) if failure == "short" else (2, 4, 4)
        mask = np.zeros(shape, dtype=bool) if failure == "zero" else np.ones(shape, dtype=bool)
        detection = types.SimpleNamespace(
            segmentation_mask_rle=types.SimpleNamespace(decode=lambda: mask),
            phrase="car",
            to_dict=lambda: {
                "phrase": "car",
                "segmentation_mask_rle": {
                    "mask_shape": shape,
                    "data": {"size": [int(np.prod(shape)), 1], "counts": b"0P1"},
                },
            },
        )
        if failure == "race":
            output.write_bytes(b"other writer")
        return [detection]

    monkeypatch.setattr(model, "generate_single", generate)
    if failure == "setup":
        monkeypatch.setattr(model, "setup", lambda self: (_ for _ in ()).throw(RuntimeError("setup failed")))
    if failure == "dump":

        def fail_dump(data, stream):
            stream.write(b"partial")
            raise OSError("write failed")

        monkeypatch.setattr(validation.pickle, "dump", fail_dump)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        validation.recompute(root, video, caption, output)
    assert Path.cwd() == before
    assert not list(output.parent.glob(f".{output.name}.*"))
    if failure == "race":
        assert output.read_bytes() == b"other writer"
    else:
        assert not output.exists()


def test_compare_cli_reports_json_and_failure_for_changed_repeat(masks):
    import json

    mask, (official, first, second) = masks
    mask[2, 0, 0] = 1
    save(second, mask)
    result = subprocess.run(
        [
            sys.executable,
            str(Path(validation.__file__)),
            "--evaluator-root",
            str(ROOT),
            "compare",
            "--official-gt",
            str(official),
            "--recomputed",
            str(first),
            str(second),
            "--max-frames",
            "2",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert not report["passed"]
    assert report["evaluator"]["source_sha256"]["models/grounded_sam_v2.py"]


@requires_evaluator
def test_recompute_calls_public_model_contract_and_preserves_inputs(monkeypatch, tmp_path):
    import types

    import torch

    # This stand-in checks the runner contract only; it is not SAM2 inference.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test device")
    root = tmp_path / "evaluator"
    make_evaluator(root)
    sam = root / "checkpoint/sam2/sam2_hiera_large.pt"
    dino = root / "checkpoint/IDEA-Research/grounding-dino-tiny/config.json"
    for path in (sam, dino, dino.parent / "model.safetensors"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture")
    video, caption, output = (tmp_path / name for name in ("video.mp4", "caption.json", "output.pkl"))
    video.write_bytes(b"test video")
    caption.write_text('{"caption": "dataset caption"}')
    calls = []
    monkeypatch.setattr(validation, "read_video_shape", lambda path: (2, 4, 4))

    class Model:
        def setup(self):
            calls.append(("setup", Path.cwd()))

        def generate_single(self, path, text):
            calls.append(("generate_single", path, text))
            return [schema.SAMV2Detection("car", schema.RleMaskSAMv2.encode(np.ones((2, 4, 4), dtype=np.uint8)))]

    monkeypatch.setitem(sys.modules, "models.grounded_sam_v2", types.SimpleNamespace(GroundedSAMV2=Model))
    previous = Path.cwd()
    report = validation.recompute(root, video, caption, output)
    assert calls == [("setup", root), ("generate_single", str(video), "dataset caption")]
    assert Path.cwd() == previous
    assert video.read_bytes() == b"test video"
    assert caption.read_text() == '{"caption": "dataset caption"}'
    assert report["passed"]
    assert report["checkpoint_sha256"]["sam2/sam2_hiera_large.pt"] == validation.sha256(sam)
    assert validation.load_detections(output)[0].phrase == "car"
    with pytest.raises(FileExistsError):
        validation.recompute(root, video, caption, output)
