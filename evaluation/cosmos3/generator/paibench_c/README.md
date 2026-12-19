<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos3 PAI-Bench-C (Conditional Generation) Reproduction

End-to-end recipe for reproducing the PAI-Bench Conditional Generation (PAI-Bench-C) benchmark
with Cosmos3 (Nano or Super) using the native Cosmos Framework PyTorch entrypoint
(`python -m cosmos_framework.scripts.inference`) and the public
[`physical-ai-bench`](https://github.com/SHI-Labs/physical-ai-bench) evaluation library.

PAI-Bench-C evaluates video generation conditioned on spatial control signals across 600 tasks
and four control modalities:

- **edge** — Canny edge map conditioning (`canny/task_XXXX.mp4`); scored with Canny F1 score.
- **blur** — Blurred reference conditioning (`blur/task_XXXX.mp4`); scored with SSIM.
- **depth** — Depth map conditioning (`depth_vids/task_XXXX.mp4`); scored with scale-invariant RMSE (si-RMSE).
- **seg** — Segmentation map conditioning (`sam2_vids/task_XXXX.mp4`); scored with mIoU / recall.

All modalities also report DOVER video quality. Each modality generates 121 frames at 30 FPS, 720p.

## Quick Start

Run the examples below from `evaluation/cosmos3/generator/paibench_c/` in the Cosmos
checkout. The launcher reuses an existing Framework checkout in `packages/cosmos3` or
`packages/cosmos-framework`, or clones it into `packages/cosmos-framework`. Set
`COSMOS3_REPO` to use a separate Framework checkout or choose another clone destination.
Standalone and legacy layouts remain supported.

```bash
# Set your HuggingFace token once (needed for gated model and dataset downloads)
export HF_TOKEN=hf_...

# Quick smoke-test: 4 tasks, edge modality, Cosmos3-Nano (default)
bash run_paibench_c.sh

# Quick smoke-test: 4 tasks, all 4 modalities, Cosmos3-Nano
PAIBENCH_C_MODALITIES="edge blur depth seg" bash run_paibench_c.sh

# Full 600-task run, Cosmos3-Nano (run once per modality)
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Nano PAIBENCH_C_MODALITIES=edge  bash run_paibench_c.sh
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Nano PAIBENCH_C_MODALITIES=blur  bash run_paibench_c.sh
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Nano PAIBENCH_C_MODALITIES=depth bash run_paibench_c.sh
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Nano PAIBENCH_C_MODALITIES=seg   bash run_paibench_c.sh

# Full 600-task run, Cosmos3-Super (run once per modality)
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Super PAIBENCH_C_MODALITIES=edge  bash run_paibench_c.sh
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Super PAIBENCH_C_MODALITIES=blur  bash run_paibench_c.sh
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Super PAIBENCH_C_MODALITIES=depth bash run_paibench_c.sh
PAIBENCH_C_NUM_SAMPLES=600 PAIBENCH_C_CHECKPOINT=Cosmos3-Super PAIBENCH_C_MODALITIES=seg   bash run_paibench_c.sh

# Skip dependency install on subsequent runs
SKIP_INSTALL=1 bash run_paibench_c.sh

# Generation only — skip evaluation
SKIP_EVAL=1 bash run_paibench_c.sh

# Evaluation only — skip generation (videos already exist)
SKIP_GEN=1 bash run_paibench_c.sh
```

Alternatively, open `run_with_cosmos_framework.ipynb` for an interactive step-by-step walkthrough
with inline video previews and metric display.

Before scoring, the shell launcher checks that each modality's `videos/` directory
contains exactly one MP4 per task in its `input.jsonl`. For evaluation-only runs
without that manifest, the launcher uses the first `PAIBENCH_C_NUM_SAMPLES` tasks
in sorted task-ID order. It rejects missing, extra, or duplicate task IDs
and MP4s below the same 50 KB threshold used during generation. Each task
also needs its reference video and caption in the evaluation dataset.

## Files

- `run_paibench_c.sh` — self-contained bash script; mirrors every step of the notebook.
- `run_with_cosmos_framework.ipynb` — interactive notebook (demo case + four full-sweep cells).
- `assets/tasks.json` — 600 task entries, each with:
  - `prompt` — the structured generation prompt, stored as a JSON string.
  - `seed`, `fps` and `aspect_ratio` — per-task overrides applied by the launcher and notebook.
  - `video_path`, `canny_path`, `blur_path`, `depth_path`, `seg_path` — relative paths within the HF dataset to the GT video and each control-signal video.
  - `negative_prompt` — shared negative prompt.

## Export the generation prompts

To inspect or reuse the public recipe's 600 prompts, run this command from the
recipe directory with a new destination. It uses only the Python standard library.

```bash
python paibench_c_helpers.py export-prompts ./exported-prompts
```

For example, `exported-prompts/task_0000/prompt.json` contains the exact
`prompt` text for `task_0000` in [assets/tasks.json](assets/tasks.json).
The export preserves the existing prompts. It does not regenerate them from
dataset captions or establish parity with the paper's internal evaluation.
The generation commands already read the prompts directly from the task list.

The public task list does not record a caption-conversion script, its version,
conversion model/settings, or a mapping to the paper's internal prompt artifacts.
Exporting these strings verifies the public generation inputs only. Reconstructing
the original conversion requires the authors' conversion code and input revisions,
plus hashes or another explicit mapping to the Table 16 prompts.

## Dataset

The GT videos and pre-computed control signals come from the Hugging Face dataset
[`shi-labs/physical-ai-bench-conditional-generation`](https://huggingface.co/datasets/shi-labs/physical-ai-bench-conditional-generation),
cloned via `git clone` (Git LFS). Evaluation reads the dataset's reference
captions from `captions/<task_id>.json`. Generation uses the separate
`prompt` field in `assets/tasks.json`.

Dataset layout (under `$PAIBENCH_C_DATASET_ROOT`):

```
physical-ai-bench-conditional-generation/
├── videos/           # 600 GT reference videos (task_0000.mp4 … task_0599.mp4)
├── canny/            # pre-computed Canny edge maps     (control input: edge)
├── blur/             # pre-computed blur references     (control input: blur)
├── depth_vids/       # pre-computed depth maps          (control input: depth)
├── sam2_vids/        # pre-computed SAM2 seg maps       (control input: seg)
├── depth_npzs/       # pre-cached GT depth arrays      (eval: ignored — GT depth recomputed on the fly)
├── sam2_pkls/        # pre-cached GT seg masks          (eval: ignored — GT seg recomputed on the fly)
├── captions/         # per-task captions (task_XXXX.json)
└── metadata.csv      # task index with paths and base captions
```

## Sampling Settings

| Setting                    | edge | blur | depth | seg |
| -------------------------- | ---: | ---: | ----: | --: |
| num_frames                 |  121 |  121 |   121 | 121 |
| fps                        |   30 |   30 |    30 |  30 |
| resolution                 | 720p | 720p |  720p | 720p |
| num_steps                  |   50 |   50 |    50 |  50 |
| guidance                   |  3.0 |  3.0 |   3.0 | 3.0 |
| control_guidance           |  1.5 |  1.5 |   1.5 | 2.0 |
| seed                       | 2025 | 2025 |  2025 | 2025 |
| emphasize_control_in_prompt | false | false | false | false |

> `fps`, `aspect_ratio`, and `seed` in the spec are overridden per-task from `assets/tasks.json`.
> `emphasize_control_in_prompt: false` disables the automatic control-hint suffix appended to the prompt.

## Reference Scores

The primary metric for each modality is **bold**. All other metrics are cross-modality diagnostics.
SI-RMSE is lower-is-better; all others are higher-is-better.

> All scores were computed with upstream [`SHI-Labs/physical-ai-bench`](https://github.com/SHI-Labs/physical-ai-bench) at commit `2f3b687` (which includes [PR #8](https://github.com/SHI-Labs/physical-ai-bench/pull/8) for depth SI-RMSE outlier blow-up and DOVER score bias) plus the bundled patch `patches/physical-ai-bench-metric-alignment.patch`, which applies the remaining fixes listed under "Changes to PAI-Bench-C" below. The script clones the library and verifies the pin and the patch on every run. Override the source with `PAIBENCH_EVAL_GIT_URL` / `PAIBENCH_EVAL_GIT_COMMIT` / `PAIBENCH_EVAL_PATCH` (`""` skips the pin or the patch); a checkout you provide through `PAIBENCH_EVAL_ROOT` keeps its commit and is only checked for the patch.
>
> GT segmentation masks and GT depth maps are recomputed on the fly from the raw GT videos (`--force_recompute_gt_seg --force_recompute_gt_depth`) rather than using the pre-cached pkl/npz files bundled with the dataset. Predicted segmentation is always computed from the original pred video bytes (no lossy re-encode).


### Cosmos3-Nano (600 tasks)

| Modality | **Primary metric** | Canny F1 | Blur SSIM | Depth SI-RMSE ↓ | Seg mIoU | Seg Recall | DOVER |
| -------- | -----------------: | -------: | --------: | --------------: | -------: | ---------: | ----: |
| **edge** | Canny F1 **0.491** | 0.491 | 0.853 | 0.556 | 0.765 | 0.704 | 10.14 |
| **blur** | Blur SSIM **0.902** | 0.292 | 0.902 | 0.458 | 0.770 | 0.700 | 9.91 |
| **depth** | Depth si-RMSE **0.610** | 0.190 | 0.748 | 0.610 | 0.738 | 0.683 | 10.75 |
| **seg** | Seg mIoU **0.753** | 0.154 | 0.708 | 0.789 | 0.753 | 0.676 | 10.60 |

### Cosmos3-Super (600 tasks)

> Set `PAIBENCH_C_CHECKPOINT=Cosmos3-Super` to reproduce these scores.

| Modality | **Primary metric** | Canny F1 | Blur SSIM | Depth SI-RMSE ↓ | Seg mIoU | Seg Recall | DOVER |
| -------- | -----------------: | -------: | --------: | --------------: | -------: | ---------: | ----: |
| **edge** | Canny F1 **0.502** | 0.502 | 0.863 | 0.529 | 0.764 | 0.713 | 10.09 |
| **blur** | Blur SSIM **0.906** | 0.306 | 0.906 | 0.437 | 0.770 | 0.705 | 9.98 |
| **depth** | Depth SI-RMSE **0.560** | 0.200 | 0.758 | 0.560 | 0.756 | 0.687 | 10.62 |
| **seg** | Seg mIoU **0.751** | 0.159 | 0.709 | 0.747 | 0.751 | 0.683 | 10.62 |


## Notes
The reference scores above may differ slightly from those reported in the Cosmos3 paper. The paper scores were computed with the internal evaluation pipeline; the scores here use the public [`physical-ai-bench`](https://github.com/SHI-Labs/physical-ai-bench) library, pinned and patched as described under "Changes to PAI-Bench-C" below. Minor numerical differences can also arise from library version changes (PyTorch, Transformers, SAM2).

## Changes to PAI-Bench-C

The reference scores above were produced with upstream
[`SHI-Labs/physical-ai-bench`](https://github.com/SHI-Labs/physical-ai-bench) at commit `2f3b687`
plus the bundled patch `patches/physical-ai-bench-metric-alignment.patch`.
Together they apply nine bug fixes. The outlier cap and the two DOVER fixes landed upstream in
[PR #8](https://github.com/SHI-Labs/physical-ai-bench/pull/8); the patch carries the other six,
pins the `transformers` / `sam2` versions, adds a `decord` compatibility shim for aarch64 hosts,
and evaluates tasks in fixed-size batches (`PAIBENCH_C_EVAL_BATCH_SIZE`, default 30) to bound CPU memory:

| Area | Root cause | Fix |
| ---- | ---------- | --- |
| **Depth si-RMSE — resize** | Predicted depth resized with `cv2.INTER_NEAREST`, introducing quantisation error. | Use `INTER_AREA` when downsampling, `INTER_LINEAR` when upsampling (`metrics_canny_blur_depth.py`). |
| **Depth si-RMSE — outlier cap** | A single extreme per-pixel residual could dominate the mean-squared error and blow up SI-RMSE for an entire video. | Cap per-pixel residuals at ±10.0 before squaring (`per_pixel_error_cap=10.0` in `compute_depth_error_video_sirmse`). |
| **DOVER — deterministic** | DOVER's spatial patch sampler uses `torch.randint` / `np.random.randint` without a fixed seed, causing score variation between runs. | Seed `torch.manual_seed(0)` and `np.random.seed(0)` inside `get_technical_view()`, saving and restoring global RNG state. |
| **DOVER — original bytes** | `dover_single_task` decoded the video to a numpy array then re-encoded it to MP4 bytes via imageio (lossy H.264, CRF ≈ 28) before passing to DOVER, introducing a systematic ~1.1 point downward bias. | Read raw file bytes directly with `Path(pred_video_file).read_bytes()` — no re-encode. |
| **Canny F1 — RGB→GRAY** | `cv2.Canny` was called on raw RGB frames; OpenCV treated them as BGR, swapping the R/B channel weights in the implicit grayscale conversion. | Explicitly convert with `cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)` before calling `cv2.Canny` (`video_to_canny_and_blur.py`). |
| **Seg mIoU / Recall** | Empty masks (objects SAM2 failed to track in any frame) were included in the IoU denominator, deflating scores. | Add `is_mostly_inside()` filter in `segmentation_metrics.py` to drop fully-empty masks before matching; when nothing is left on either side the metric reports `(0.0, 0.0)` instead of failing on an empty tensor stack. |
| **Seg — SAM2 version** | Bundled `third_party/Grounded-SAM-2` ships an older SAM2 with different mask-propagation logic. | Pin `sam2==1.1.0` in `pyproject.toml`; force-reinstall after the editable install so site-packages wins. Also add `frames_tracked_per_obj` to `pack2tensor()` (required by `sam2>=1.1.0`). |
| **Seg — GroundingDINO API** | `transformers>=5.0` renamed `threshold=` to `box_threshold=` in `post_process_grounded_object_detection`; the old keyword was silently ignored, disabling box filtering. | Pin `transformers==4.46.3`; use `box_threshold=` at the call site in `grounded_sam_v2.py`. |
| **Seg — deterministic sampling** | `sample_points_from_masks()` used the global `np.random.choice`, causing run-to-run recall variance of ~1 object. | Seed a per-mask `np.random.default_rng` from the mask's pixel coordinates for reproducible point sampling. |

Regression checks for the patched scorer live in `tests/metric_alignment_patch_test.py`. Run them from this directory
with an environment that has the scorer's dependencies (the checkout's own `.venv` after `uv sync` works):
`PAIBENCH_EVAL_ROOT=<checkout>/physical-ai-bench/conditional_generation python -m pytest tests/`.

## Small segmentation reproducibility check

[validate_segmentation.py](validate_segmentation.py) checks the real public sampler
and compares saved SAM2 detections with official GT. It does not run Cosmos generation,
depth, DOVER, or the full benchmark. Run the commands below from this recipe directory.
Use a trusted evaluator checkout and trusted assets. The loader accepts only plain
data opcodes and the detection/RLE schema; it rejects globals, object construction,
persistent references, and extension opcodes, including cached extensions. It does
not provide resource limits for large files or sandbox the evaluator's native RLE decoder.

Use the patched evaluator environment prepared by the notebook's evaluator setup cell,
or prepare a separate checkout at the same pin and apply the recipe patch:

```bash
git clone https://github.com/SHI-Labs/physical-ai-bench.git /tmp/paibench-c-evaluator
git -C /tmp/paibench-c-evaluator checkout --detach 2f3b687410029b98397fbc51fa4de36bfd45627d
git -C /tmp/paibench-c-evaluator apply "$PWD/patches/physical-ai-bench-metric-alignment.patch"
export PAIBENCH_EVAL_ROOT=/tmp/paibench-c-evaluator/conditional_generation
```

The sampler command needs only NumPy. The comparison and tests also need the scorer's
CPU dependencies (`torch`, `opencv-python-headless`, `scipy`, `pycocotools`, `attrs`,
`cattrs`, `matplotlib`, `imageio`, `loguru`; tests additionally need `pytest` and
`nbformat`). Install missing packages in a private virtual environment. Neither CPU
check imports SAM2 or needs model checkpoints.
Sampler, loader, identity, and recompute failure-path unit tests also run without an
evaluator checkout; only real-schema/scorer integration cases skip when unavailable.
The negative sampler control uses a fixed unseeded fixture, so it also works with
non-Git evaluator copies or an evaluator with the recipe patch committed to HEAD.

```bash
python validate_segmentation.py --evaluator-root "$PAIBENCH_EVAL_ROOT" sampler > sampler.json
python -m pytest -c tests/pytest.ini tests/
```

The sampler check covers both replacement branches, valid `(x, y)` coordinates,
mask-order independence, and preservation of global NumPy RNG state across 20 seeds.
This establishes point-sampling reproducibility only. It does not establish repeated
GroundingDINO detections, SAM2 propagation, or determinism across devices or versions.

For a single source-video check, obtain these three files from a fixed revision of the
[official dataset](https://huggingface.co/datasets/shi-labs/physical-ai-bench-conditional-generation):
`videos/task_0000.mp4`, `captions/task_0000.json`, and `sam2_pkls/task_0000.pkl`.
For example, dataset revision `3357122d526dfdb7beaa97ccea138694c0cff9b7` contains them.
Keep the original GT pickle separate: the normal evaluation launcher forces GT
recomputation and can overwrite its dataset cache. Do not use a rewritten cache as
the official baseline. Record the dataset revision and downloaded file SHA-256 hashes.

The following optional step requires a CUDA evaluator environment with the recipe's
`sam2==1.1.0`, `transformers==4.46.3`, Grounded-SAM-2 setup, and SAM2/GroundingDINO
checkpoints already installed under `$PAIBENCH_EVAL_ROOT/checkpoint/`.
Use a reserved GPU and sufficient host memory for one full source clip. Each command
starts a fresh process and runs exactly the public model's `setup()` and
`generate_single()` methods once, with the dataset caption. New output paths are
required. The source video and official GT remain untouched.
The tool validates evaluator files, captions (including blank text), output parent,
nonempty checkpoint files, and video dimensions before model setup. It rejects
empty results and results whose shape differs from the source video metadata.
Temporary results are schema-checked before publication; failed writes are removed,
and publication refuses to overwrite a file created by another writer.

```bash
python validate_segmentation.py --evaluator-root "$PAIBENCH_EVAL_ROOT" recompute \
  --video /path/to/dataset/videos/task_0000.mp4 \
  --caption /path/to/dataset/captions/task_0000.json \
  --output /tmp/task_0000-repeat-a.pkl > /tmp/task_0000-repeat-a.json
python validate_segmentation.py --evaluator-root "$PAIBENCH_EVAL_ROOT" recompute \
  --video /path/to/dataset/videos/task_0000.mp4 \
  --caption /path/to/dataset/captions/task_0000.json \
  --output /tmp/task_0000-repeat-b.pkl > /tmp/task_0000-repeat-b.json
python validate_segmentation.py --evaluator-root "$PAIBENCH_EVAL_ROOT" compare \
  --official-gt /path/to/preserved-official/task_0000.pkl \
  --recomputed /tmp/task_0000-repeat-a.pkl /tmp/task_0000-repeat-b.pkl \
  --max-frames 121 > /tmp/task_0000-comparison.json
```

The JSON records evaluator source hashes, Git HEAD, package versions, input hashes,
and, for recomputation, checkpoint hashes. The comparison reports full decoded-mask
equality, including detection order and phrases, across repeats. Separately, it reports
each repeat's Hungarian mIoU/recall against official GT using the patched public scorer.
`--max-frames` limits the metric to a prefix; equality still covers every decoded frame.
Every detection must share the exact official GT `(frames, height, width)` shape;
the tool does not resize mismatched clips. Official GT and each repeat must have
nonzero pixels in the evaluated prefix. Inputs must be distinct files, including
symlink and hard-link aliases. The JSON includes each mask's prefix pixel count.
Different repeats or prefix-empty segmentations return exit status 1. Identical repeats can
pass while differing from official GT; inspect both the equality flag and GT scores.
Supplying copies of one pickle checks serialization/scoring only and cannot establish
independent inference. Equal scalar scores alone cannot establish equal masks.

CPU regression tests use synthetic RLE fixtures and the real scorer. A separate official
GT self-comparison can validate dataset loading and metric wiring without SAM2 weights;
label it as a self-control. These checks do not verify caption-conversion provenance,
the creation settings of official GT, the paper's internal evaluation, or bitwise
Table 16 parity. Full SAM2 repeats require the CUDA step above.

## Requirements

- 4-GPU Linux node (configurable via `COSMOS3_NUM_GPUS`, default 4)
- `git`
- HuggingFace account with access to the [Cosmos3 model family](https://huggingface.co/collections/nvidia/cosmos3); set `HF_TOKEN` before running

The script automatically installs `uv`, `git-lfs`, and the [`physical-ai-bench`](https://github.com/SHI-Labs/physical-ai-bench) evaluation library on first run.
