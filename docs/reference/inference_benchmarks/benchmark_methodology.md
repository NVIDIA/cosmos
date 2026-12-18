# Benchmark measurement settings

[Back to the inference benchmark index](../inference_benchmarks.md)

The benchmark pages publish measured latency and throughput with the reproducible settings retained for each workload. Measurements come from several runtime versions and campaigns; equal model, GPU, and resolution labels alone do not establish an identical workload. Missing settings are identified below rather than inferred from an example recipe.

## Reading a Generator table

Every value is seconds. Each row has one **GPUs** count that applies to every resolution in that row. Newly added Generator results use the current 1-or-8 GPU selection; two-GPU measurements are excluded, and previously published GPU counts are preserved. Keep that count fixed when comparing cells. Engines can require different counts on the same hardware. An empty cell has no validated result at that count; an out-of-memory failure, timeout, or unresolved measurement can also leave a cell empty.

The 256p tier is 320×192, 480p is 832×480, and 720p is 1280×720 where those dimensions were recorded. Nano and Super primary video workloads use 189 frames at 24 FPS. The historical Edge PyTorch and vLLM-Omni video sweep uses 121 frames. Action rollout lengths, action chunks, and transfer inputs are separate workload dimensions; an action row must not be treated as a primary-video run at the same resolution.

Generation time includes the runtime's measured generation path, including decoding where recorded; diffusion time covers denoising only. Client request time and server inference time have additional, different boundaries. The vLLM-Omni BF16 transfer rows use end-to-end wall time, converted from milliseconds to seconds. The Edge FP8 page explicitly reports request/inference time and must not be read as generation-only latency. Historical embedded Edge end-to-end timings also remain separate from datacenter generation timings.

## Generator runtime settings

| Runtime | Recorded configuration and selection |
|---|---|
| PyTorch, BF16 | Native OSS generation; latency automatic-sharding preset; CUDA graphs disabled for audiovisual and action measurements. Primary results are included where validated. |
| PyTorch, FP8 | Native generation, with a quantization recipe that differs from the mixed-step FP8 recipe used by other engines. The marked primary rows are not directly comparable with those engines. |
| vLLM-Omni, BF16 | Nano/Super primary and audiovisual runs use the 0.20 integration. Action runs use the `vllm/vllm-omni:cosmos3` image and public action samples. Forward-AV values aggregate `av_forward`, `av_left`, and `av_right`; inverse-AV values aggregate `av_inverse_0` and `av_inverse_1`. No forced `TORCH_SDPA` override was set. |
| vLLM-Omni, FP8 Nano/Super | Generation-time metric. `FLASHINFER_ATTN` is the main attention path; RTX PRO 6000 uses `CUDNN_ATTN`. Some multi-GPU configurations use a cuDNN fallback after FlashInfer incompatibility or memory failures. No action sample is assigned to an embodiment when the measurement does not identify it. |
| Diffusers, BF16 | Primary single-GPU, additional-modality, transfer, and multi-GPU workloads were measured separately. The additional single-GPU modality sweep reports best-run generation time. The multi-GPU sweep uses a different denoising-step budget, so its single-GPU values are excluded. At a published multi-GPU count, the fastest measured tensor/context-parallel split is selected. |
| Diffusers, FP8 | Generation time; 480p and 720p measurements. Both single- and multi-GPU results exist. Recorded eight-GPU splits include TP1/CP8 on H200 and TP2/CP4 on H100 or H20. |
| SGLang, BF16 | Average generation time. At a fixed GPU count, the fastest measured TP/CFG/Ring/Ulysses split is selected. Super needs multiple GPUs on several smaller-memory devices; H200 single-GPU results are also absent. |
| SGLang, FP8 | Average generation time at 480p and 720p. Recorded eight-GPU splits include TP1/CFG2/SP4/Ring1/Ulysses4 on H200 and TP2/CFG2/SP2/Ring1/Ulysses2 on H100 or H20. `GPUs = TP × CFG × SP`, with `SP = Ring × Ulysses`. |
| TensorRT-LLM | Absolute average generation time in seconds; percentage-comparison columns are excluded. The fastest measured TP/CFG/Ulysses split is selected at the row's GPU count. The measured hardware set excludes H100 NVL and H200 NVL, and this sweep has no action or FP8 results. |
| NIM Generator | FP8 latency profiles, also shown on the corresponding FP8 pages. The refreshed primary workload uses 35 steps, 189 video frames at 24 FPS, concurrency 1, one warmup request, and 10 measured image requests or 3 measured video requests. Generation-time measurements are distinct from client request latency. |

The FP8 mixed-step recipe retains the first and last three denoising steps in higher precision. Precision labels describe weights and the recorded compute recipe, not necessarily the KV cache, every layer, or every denoising step. On hardware without native FP8 compute, a weight-only path can be used; the Edge FP8 Reasoner page identifies that case.

NIM 2.0.0 Nano measurements on DGX Spark and RTX PRO 5000 are separate from the other displayed NIM latency profiles. They use FP8, 189-frame video at 24 FPS with 35 steps and guidance 6, and 61-frame AV actions at 10 FPS with 30 steps and guidance 1. Transfer uses 25 frames and 50 steps: ordinary controls use 30 FPS and guidance 3; WSM uses 10 FPS and guidance 1. Hint guidance is 1.5 for edge/depth, 2 for segmentation, and 3 for WSM. Blur uses 736×544 and is excluded from the existing resolution columns.

## Reasoner workload and timing

The November–December 2026 vLLM refresh measures BF16 and FP8 video serving. The benchmark repeats a synthetic clip. A multimodal processor cache can reuse the prepared video, and prefix caching can reuse work across requests. Disabling reuse better represents requests with distinct inputs. This does not disable the KV cache used to generate tokens within a request. Earlier results with reuse can overstate throughput for that workload. The historical RTX PRO 4500 table is labelled separately.

- **Datacenter.** vLLM 0.34.0 and AIPerf 0.7.0 use `--mm-processor-cache-gb 0` and `--no-enable-prefix-caching`. Each request contains 50 text tokens and a 30-second 374×374 H.264 MP4 at 1 or 2 FPS. Output length is fixed at 1 or 100 tokens. The qwen3 parser is enabled except for single-token Edge and Super runs. H100 NVL runs at 400 W.
- **Enterprise.** vLLM 0.34.0 runs on a single GPU or integrated system with caching disabled, 374×374 video at 1 or 2 FPS and 1 or 100 output tokens. Request counts are unavailable for these tables. DGX Station and datacenter GB300 are separate platforms.
- **Embedded.** Edge uses vLLM `0.31.1rc1.dev1+gbb87d227d`, AIPerf 0.11.0 and the same video dimensions, duration, text length and output lengths as the datacenter workload. The qwen3 parser stays enabled. The boards use JetPack 7.2.1, MAXN and `jetson_clocks`. Serving arguments include `--mm-processor-cache-gb 0 --no-enable-prefix-caching --dtype auto --kv-cache-dtype auto --tensor-parallel-size 1 --max-model-len 16384 --reasoning-parser qwen3 --limit-mm-per-prompt '{"video": 1}' --media-io-kwargs '{"video":{"num_frames": -1}}'`. The tables identify memory settings for each run.

The vLLM datacenter and embedded sweeps use 30, 192, 128 and 256 warmup requests at concurrency 1, 64, 128 and 256, respectively, followed by 50, 320, 256 and 512 measured requests. Embedded concurrency 512 uses 512 warmups and 1,024 measured requests. **Valid / total** identifies the number of usable replies and the measured request count. Partial runs describe successful replies only. Missing combinations have no validated measurement in the refreshed tables.

Latency columns report means in milliseconds. TTFT measures time to the first token, latency covers the whole request and ITL measures time between output tokens. Rates count completed requests or generated output tokens per second for the whole configuration. Concurrency counts simultaneous client requests independently of the GPU count.

### NIM 2.2.0

NIM uses vLLM 0.28.0 and AIPerf 0.11.0. Both cross-request caches are disabled (`NIM_DISABLE_MM_PREPROCESSOR_CACHE=1` and `NIM_ENABLE_KV_CACHE_REUSE=0`). The video workload uses a 30-second 374×374 clip, 50 text input tokens and 1 or 100 requested output tokens. Earlier Nano and Super tables used different resolutions and 10-second clips. Earlier embedded NIM results allowed cache reuse. Changes from those tables cannot be attributed to the release alone.

- **Datacenter.** Each run uses one GPU. FP8 and NVFP4 checkpoints are reported separately at 1, 2, 4 and 8 FPS. The default and TTFT presets each use a separate warmup before measurement. Concurrency 1, 8, 16, 32, 64, 128 and 256 correspond to 50, 50, 80, 160, 320, 256 and 512 planned requests.
- **Embedded.** Edge uses the board's default profile with DFlash speculative decoding and 0.6 video-token pruning. Thor T5000 runs at 1, 2, 4 and 8 FPS. The emulated T3000 and Orin run at 1 and 2 FPS. The first five concurrency levels above apply, with 30, 30, 48, 96 and 192 warmup requests, respectively.

**Reported / planned** shows the recorded request count and the scheduled count. A partial result describes replies with content. The Edge datacenter single-token counts cannot identify every run with an empty reply. OOM indicates that the run exhausted memory and has no performance result.

For end-to-end comparisons, match the input workload and hardware and check the request counts. Serving stacks can differ in video processing, visual-token pruning, decoding and client versions. Identical request settings do not establish equal internal work or output quality. Eager Transformers uses a separate timing protocol.

## Reproduction limits

Exact prompts, seeds, action payloads, runtime builds, and warmup/repetition counts were not retained with every historical measurement. The newer SGLang and Nano/Super FP8 vLLM-Omni tables do not provide a complete pinned software environment. Multi-GPU split selection can vary by workload and resolution. These gaps prevent an exact replay of every table cell, and measurements must not be presented as a controlled cross-runtime ranking.

Use the public [audiovisual cookbook](https://nvda.ws/49eFoNL), [action cookbook](https://nvda.ws/3Y3Bzs3), and linked model recipes for representative requests. Their sample-specific frame counts and action chunks do not establish the exact benchmark payload. No missing setting or timing is reconstructed from a recipe, a speedup summary, or a different model.

## Publication criteria

Publication is based on source reconciliation and workload validity. Source-verified measurements retain their measured performance, including differences among runtimes and platforms. Results with unresolved source verification, request accounting, or workload definitions remain blank. No value is inferred or adjusted to match an expected runtime, precision, GPU, or resolution ranking.
