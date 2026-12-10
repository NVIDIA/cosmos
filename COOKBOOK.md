<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos Cookbook

Start from what you want to achieve. Every recipe here uses Cosmos models or Cosmos Framework to help you reach an objective.

Entries marked *Coming soon* are proposed recipes under review; their links open the tracking PRs. They are not yet available on `main`, and their scope and hardware requirements may change.

<!--
Maintainer notes (not rendered):
- Every URL lives once, in the link block at the bottom. Update the definition there when a recipe moves.
- The inference entries below link to skills/ in NVIDIA/cosmos. Framework recipes keep their tracked URLs.
- Replace a recipe's Coming soon label only after its entry files are on the owning repository’s `main`.
- Available entries link to published recipes; Coming soon entries link to tracking PRs, not unmerged branch files.
- One short name per recipe. The section supplies the verb.
- Industry and GPU-budget codes are the legend's codes, nothing else. Use the same codes in each skill's
  metadata so agents can filter on them.
- ANY means the recipe is not tied to one industry. MFG covers manufacturing and other industrial sites.
- GPU budget lists every size a documented full run needs (smoke tests do not count).
  A blank cell means the recipe does not state it yet.
- The animated NEW badge after "Simulation" is assets/brand/badge-new.svg. Keep `&nbsp;` before it: a plain
  space changes the heading anchor to #simulation- and breaks every link to #simulation.
  README.md and docs/reference/models.md use the same badge; `git grep badge-new.svg` lists every use.
  Remove them all, and this note, once Simulation is no longer new.
-->

**Jump to:** [Inference](#inference) · [Simulation](#simulation) · [Post-training](#post-training) · [Distillation](#distillation) · [Quantization](#quantization) · [Evaluation](#evaluation)

<details>
<summary>Legend: industry and GPU-budget codes</summary>

| Code | Industry | Code | GPU budget |
| :-: | --- | :-: | --- |
| `ANY` | any industry | `S` | 1 GPU, up to 96 GB |
| `AV` | autonomous vehicles | `M` | 1 GPU over 96 GB, or 2–8 GPUs |
| `ROB` | robotics | `L` | 9–64 GPUs |
| `INFRA` | smart infrastructure | `XL` | more than 64 GPUs |
| `MFG` | manufacturing and industrial sites |  |  |
| `AG` | agriculture |  |  |
| `MED` | healthcare |  |  |

</details>

## Inference

| Recipe | Industry | GPU budget |
| --- | :-: | :-: |
| **[Generation][gen]**<br><sub>Text-to-image, text-to-video, image-to-video, video-to-video, with optional audio</sub> | `ANY` | `S` `M` |
| **[Visual Reasoning][reason]**<br><sub>Captioning, VQA, grounding, temporal localization, physical plausibility</sub> | `ANY` `INFRA` | `S` `M` |
| **[Action Policy][action]**<br><sub>Forward dynamics, inverse dynamics, policy</sub> | `AV` `ROB` | `S` |
| **[Transfer][transfer]**<br><sub>Spatial controls: edge, blur, depth, segmentation, world-scenario map, multi-control</sub> | `ANY` `AV` | `S` `M` |
| **[NIM deployment][nim]**<br><sub>Choose a run time (generation/reasoning), run accelerated inference from one container · [support matrix][nim-matrix]</sub> | `ANY` | `S` `M` |
| **[Habitat augmentation][biotrove]**<br><sub>Turn specimen photographs into field-habitat video with Cosmos3-Nano-Sim-Transfer</sub> | `AG` | `S` |

## Simulation&nbsp;<a href="#simulation"><img src="assets/brand/badge-new.svg" alt="New"></a>

| Recipe | Industry | GPU budget |
| --- | :-: | :-: |
| **[Multi-view multi-sensor driving SDG][transfer-auto]**<br><sub>Fine-tune Cosmos on driving data for multi-view + LiDAR joint generation · [Try example checkpoint][try-transfer-auto]</sub> | `AV` | `L` |
| **[Autoregressive driving simulation][sim-auto]**<br><sub>Build autoregressive multi-view driving simulator · [Try example checkpoint][try-sim-auto]</sub> | `AV` | `M` |
| **[Autoregressive bimanual simulation][sim-bimanual]**<br><sub>Build interactive neural simulator for robot policy· [Try example checkpoint][try-bimanual]</sub> | `ROB` | `M` |
| **[Autoregressive sim-to-real transfer][sim-transfer]**<br><sub>Build autoregressive sim-to-real transfer model · [Try example checkpoint][try-sim-transfer]</sub> | `ROB` | `M` |
| **[Robot failure generation][failuregen]**<br><sub>Generate and review candidate YAM bimanual failure videos from transferred actions</sub> | `ROB` | `M` |
| **[Surgical simulation][surgical-pr]**<br><sub>*Coming soon* · Post-train Cosmos-H forward dynamics on SutureBot and evaluate held-out clips</sub> | `MED` | `M` |
| **[LIBERO neural simulator][robotics-pr]**<br><sub>*Coming soon* · Post-train forward/inverse dynamics and measure held-out video fidelity</sub> | `ROB` | `S` `M` |
| **[AgiBot bimanual replay][robotics-pr]**<br><sub>*Coming soon* · Evaluate Sim-Bimanual on recorded actions against frozen-frame and wrong-action controls</sub> | `ROB` | `S` |
| **[11-camera driving example][auto-11-camera-pr]**<br><sub>*Coming soon* · Transfer-Auto WSM controls, generated reference views and LiDAR assets</sub> | `AV` |  |

## Post-training

| Recipe | Industry | GPU budget |
| --- | :-: | :-: |
| **[Generation][ft-gen]**<br><sub>Post-train with your captioned video: full SFT or LoRA</sub> | `ANY` | `M` |
| **[Reasoning][ft-reason]**<br><sub>Alignment SFT and physical-plausibility SFT</sub> | `ANY` | `M` |
| **[Action policy][ft-policy]**<br><sub>Post-train a policy, then evaluate it closed-loop: DROID, LIBERO, RoboCasa</sub> | `ROB` | `L` `XL` |
| **[Forward dynamics][ft-fd]**<br><sub>Post-train a forward-dynamics model on DROID</sub> | `ROB` | `M` |
| **[Vineyard LoRA][bonsai-vineyard]**<br><sub>Post-train on Bonsai vineyard video; compare base and tuned generation with image, depth or segmentation inputs</sub> | `AG` | `S` `M` |
| **[Robot-video question answering][robovqa-sft]**<br><sub>Fine-tune Qwen3-VL-8B on RoboVQA with Cosmos Framework; score before and after</sub> | `ROB` | `M` |
| **[Reasoner AutoML][automl]**<br><sub>Search SFT hyperparameters or optimize prompts against a fixed checkpoint</sub> | `ANY` | `M` |
| **[Worker safety][worker-safety]**<br><sub>Post-train the Cosmos3-Edge reasoner on iSafetyBench with full SFT or LoRA; classify industrial hazards</sub> | `MFG` | `S` |
| **[Action Policy (Light)][robotics-pr]**<br><sub>*Coming soon* · Post-train a Nano LIBERO-10 policy on one 256 GB GPU and evaluate it closed-loop</sub> | `ROB` | `S` `M` |
| **[Edge action policy][edge-policy-pr]**<br><sub>*Coming soon* · Post-train Cosmos3-Edge on LIBERO-10 and evaluate manipulation success</sub> | `ROB` | `M` |
| **[LiDAR tokenizer][lidar-train-pr]**<br><sub>*Coming soon* · Continue tokenizer training on measured LiDAR; evaluate and export adapted weights</sub> | `AV` |  |
| **[Windows-on-Arm reasoner][windows-pr]**<br><sub>*Coming soon* · Native RTX Spark LoRA SFT, export and video-QA evaluation</sub> | `ANY` |  |
| **[QLoRA][qlora-pr]**<br><sub>*Coming soon* · Experimental one-GPU post-training for Qwen3-VL, Alpamayo-R1 and GR00T N1.7</sub> | `ANY` `AV` `ROB` | `S` |

## Distillation

| Recipe | Industry | GPU budget |
| --- | :-: | :-: |
| **[4-step students][distill]**<br><sub>4-step distillation guide, text-to-image, image-to-video</sub> | `ANY` | `L` |

## Quantization

| Recipe | Industry | GPU budget |
| --- | :-: | :-: |
| **[Quantization][quantization]**<br><sub>FP8 export: Edge/Nano/Super video and Super base/4-step images; NVFP4 export: Nano/Super video</sub> | `ANY` | `S` `M` |
| **[Transfer-Auto FP8][transfer-fp8-pr]**<br><sub>*Coming soon* · Calibrate and export a multiview video/LiDAR checkpoint through native inference</sub> | `AV` |  |
| **[Transfer-Auto INT8][transfer-int8-pr]**<br><sub>*Coming soon* · Export SmoothQuant INT8 checkpoints with a mixed-precision inference policy</sub> | `AV` |  |

## Evaluation

| Benchmarks | Industry | GPU budget |
| --- | :-: | :-: |
| **Generation**<br><sub>[PAI-Bench-G][paibench-g] video · [PAI-Bench-C][paibench-c] controlled video · [PhysicsIQ][physics-iq] physics · [UniGenBench][unigenbench] images · [RBench][rbench] robotics</sub> | `ANY` `ROB` | `M` |
| **Reasoning**<br><sub>[TAR & VANTAGE][vlmevalkit] with VLMEvalKit, on any OpenAI-compatible endpoint</sub> | `INFRA` | `S` |
| **[Custom-rig adherence][rig-eval-pr]**<br><sub>*Coming soon* · Compare requested-rig and fitted geometry errors on generated multiview video</sub> | `AV` |  |
| **[LiDAR reconstruction and generation][lidar-eval-pr]**<br><sub>*Coming soon* · Score reconstruction, distribution, temporal and object-level metrics</sub> | `AV` |  |

---

[gen]: https://nvda.ws/49eFoNL
[reason]: https://nvda.ws/4jN9eid
[action]: https://nvda.ws/3Y3Bzs3
[transfer]: https://nvda.ws/4B9RkMt
[nim]: https://nvda.ws/3W4aNzd
[nim-matrix]: https://nvda.ws/3U5M3G0
[quantization]: https://nvda.ws/4zcsEl5
[transfer-auto]: https://nvda.ws/4eDpIqn
[try-transfer-auto]: https://nvda.ws/4feDm3n
[sim-auto]: https://nvda.ws/4CaY524
[try-sim-auto]: https://nvda.ws/3XgUuzq
[sim-bimanual]: https://nvda.ws/4t3wkE9
[try-bimanual]: https://nvda.ws/4BdGpS9
[sim-transfer]: https://nvda.ws/4j1EsAB
[try-sim-transfer]: https://nvda.ws/4zQJshL
[ft-gen]: https://nvda.ws/4idFCsq
[ft-reason]: https://nvda.ws/4zCYwji
[ft-policy]: https://nvda.ws/4yAmivs
[ft-fd]: https://nvda.ws/4jA1AIw
[distill]: https://nvda.ws/487r6O2
[paibench-g]: https://nvda.ws/4jCX8ai
[paibench-c]: https://nvda.ws/3WaXpcJ
[physics-iq]: https://nvda.ws/3VOBs31
[unigenbench]: https://nvda.ws/4ACcEun
[rbench]: https://nvda.ws/3WmyAup
[vlmevalkit]: https://nvda.ws/3Xu4uW8
[failuregen]: https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-failuregen-yam-bimanual/SKILL.md
[bonsai-vineyard]: https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora/SKILL.md
[robovqa-sft]: https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-qwen3-vl-robovqa-sft/SKILL.md
[automl]: https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos-automl/SKILL.md
[biotrove]: https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-sim-transfer-biotrove-habitat/SKILL.md
[worker-safety]: https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-edge-worker-safety/SKILL.md
[surgical-pr]: https://github.com/NVIDIA/cosmos-framework/pull/420
[robotics-pr]: https://github.com/NVIDIA/cosmos-framework/pull/391
[auto-11-camera-pr]: https://github.com/NVIDIA/cosmos/pull/436
[edge-policy-pr]: https://github.com/NVIDIA/cosmos-framework/pull/278
[lidar-train-pr]: https://github.com/NVIDIA/cosmos-framework/pull/378
[windows-pr]: https://github.com/NVIDIA/cosmos-framework/pull/413
[qlora-pr]: https://github.com/NVIDIA/cosmos-framework/pull/405
[transfer-fp8-pr]: https://github.com/NVIDIA/cosmos-framework/pull/437
[transfer-int8-pr]: https://github.com/NVIDIA/cosmos-framework/pull/441
[rig-eval-pr]: https://github.com/NVIDIA/cosmos-framework/pull/463
[lidar-eval-pr]: https://github.com/NVIDIA/cosmos-framework/pull/433
