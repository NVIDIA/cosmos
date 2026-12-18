# Inference Benchmarks

> This page is about **speed** (latency, throughput). For **quality** benchmarks (PAIBench, Physics-IQ, VLMEvalKit, ...), see [`evaluation/`](https://nvda.ws/4AGwXXC).

These reports collect inference benchmarks for Cosmos3. **Generator** pages measure image, video, audiovisual, and action-generation latency across PyTorch, vLLM-Omni, Diffusers, SGLang, TensorRT-LLM, and NIM where results are available. **Reasoner** sections below measure VLM serving and token-generation performance for text, image, and video inputs through vLLM and Hugging Face Transformers, with separate NIM serving sections.

Results are published incrementally from NVIDIA internal measurements. **Empty cells have no validated measurement at the stated configuration**. A run may be unmeasured, unsuccessful, or awaiting validation; blanks do not establish lack of support. See each model page or section for workload details and data-source definitions.

## Generator benchmarks

Generator results are organized by model so future checkpoints can be added without expanding this page into another wall of tables. Use the section links for modality-oriented navigation. The FP8 pages cover Edge, Nano, and Super; every other Generator page reports BF16, except NIM rows, which are FP8. The FP8 pages can select different GPU counts, so compare only matching configurations.

| Model | Primary vision generation | Additional audiovisual generation | Transfer generation | Action generation |
|---|---|---|---|---|
| Cosmos3-Edge | [t2v, i2v, t2i](inference_benchmarks/cosmos3-edge-generator.md#text-to-video-t2v) | [v2v](inference_benchmarks/cosmos3-edge-generator.md#video-to-video-v2v) | Not reported | [Forward and inverse dynamics](inference_benchmarks/cosmos3-edge-generator.md#forward-dynamics--autonomous-vehicle-av) |
| Cosmos3-Nano | [t2v, i2v, t2i](inference_benchmarks/cosmos3-nano-generator.md#primary-vision-generation) | [v2v, t2av, v2av, i2av](inference_benchmarks/cosmos3-nano-generator.md#additional-audiovisual-generation) | [blur, depth, edge, multi_control, seg, wsm](inference_benchmarks/cosmos3-nano-generator.md#transfer-generation) | [Forward dynamics, inverse dynamics, policy](inference_benchmarks/cosmos3-nano-generator.md#action-generation) |
| Cosmos3-Super | [t2v, i2v, t2i](inference_benchmarks/cosmos3-super-generator.md#primary-vision-generation) | [v2v, t2av, v2av, i2av](inference_benchmarks/cosmos3-super-generator.md#additional-audiovisual-generation) | [blur, depth, edge, multi_control, seg, wsm](inference_benchmarks/cosmos3-super-generator.md#transfer-generation) | [Forward dynamics, inverse dynamics, policy](inference_benchmarks/cosmos3-super-generator.md#action-generation) |
| Cosmos3-Edge-FP8 | [t2v, i2v, t2i](inference_benchmarks/cosmos3-edge-fp8-generator.md#text-to-video-t2v) | Not reported | Not reported | [Base Edge with DROID inputs](inference_benchmarks/cosmos3-edge-fp8-generator.md#policy--base-edge-with-droid-inputs) |
| Cosmos3-Nano-FP8 | [t2v, i2v, t2i](inference_benchmarks/cosmos3-nano-fp8-generator.md#primary-vision-generation) | [v2v, t2av, v2av, i2av](inference_benchmarks/cosmos3-nano-fp8-generator.md#additional-audiovisual-generation) | [blur, depth, edge, multi_control, seg, wsm](inference_benchmarks/cosmos3-nano-fp8-generator.md#transfer-generation) | [Forward dynamics, inverse dynamics, policy](inference_benchmarks/cosmos3-nano-fp8-generator.md#action-generation) |
| Cosmos3-Super-FP8 | [t2v, i2v, t2i](inference_benchmarks/cosmos3-super-fp8-generator.md#primary-vision-generation) | [v2v, t2av, v2av, i2av](inference_benchmarks/cosmos3-super-fp8-generator.md#additional-audiovisual-generation) | [blur, depth, edge, multi_control, seg, wsm](inference_benchmarks/cosmos3-super-fp8-generator.md#transfer-generation) | [Forward dynamics, inverse dynamics, policy](inference_benchmarks/cosmos3-super-fp8-generator.md#action-generation) |

## FP8 Reasoner benchmarks

- [Cosmos3-Edge-FP8 Reasoner](inference_benchmarks/cosmos3-edge-fp8-reasoner.md): datacenter, enterprise, and embedded vLLM serving, plus datacenter and embedded NIM.
- [Cosmos3-Nano-FP8 Reasoner](inference_benchmarks/cosmos3-nano-fp8-reasoner.md): measured datacenter, enterprise, and GB300 vLLM serving, plus datacenter NIM.
- [Cosmos3-Super-FP8 Reasoner](inference_benchmarks/cosmos3-super-fp8-reasoner.md): datacenter vLLM and NIM serving measurements.

See [measurement settings and reproduction limits](inference_benchmarks/benchmark_methodology.md) and [coverage and validation notes](inference_benchmarks/benchmark_update_notes.md).

## Reasoner benchmarks

The vLLM and NIM tables below use **BF16 weights**. See [FP8 Reasoner benchmarks](#fp8-reasoner-benchmarks) for FP8 results and [workload and cache settings](inference_benchmarks/benchmark_methodology.md#reasoner-workload-and-timing) for the measurement protocol.

- [Cosmos3-Edge Reasoner](#cosmos3-edge-reasoner)
  - [RTX PRO 4500 Blackwell Server Edition](#rtx-pro-4500-blackwell-server-edition)
  - [RTX PRO 6000 Blackwell Server Edition](#rtx-pro-6000-blackwell-server-edition)
  - [Embedded-Platform Eager Transformers](#embedded-platform-eager-transformers)
  - [Edge datacenter vLLM](#edge-datacenter-vllm)
  - [Edge enterprise vLLM](#edge-enterprise-vllm)
  - [Edge embedded vLLM](#edge-embedded-vllm)
  - [Embedded NIM serving (BF16)](#embedded-nim-serving-bf16)
- [Cosmos3-Nano Reasoner](#cosmos3-nano-reasoner)
  - [RTX PRO 6000 Blackwell](#rtx-pro-6000-blackwell)
  - [H20](#h20)
  - [H100 NVL](#h100-nvl)
  - [H200 NVL](#h200-nvl)
  - [H100 80GB HBM3 (SXM)](#h100-80gb-hbm3-sxm)
  - [H200 141GB HBM3](#h200-141gb-hbm3)
  - [B200](#b200)
  - [B300](#b300)
  - [GB300](#gb300)
  - [Nano enterprise vLLM](#nano-enterprise-vllm)
- [Cosmos3-Super Reasoner](#cosmos3-super-reasoner)
  - [RTX PRO 6000 Blackwell](#rtx-pro-6000-blackwell-1)
  - [H20](#h20-1)
  - [H100 NVL](#h100-nvl-1)
  - [H200 NVL](#h200-nvl-1)
  - [H100 80GB HBM3 (SXM)](#h100-80gb-hbm3-sxm-1)
  - [H200 141GB HBM3](#h200-141gb-hbm3-1)
  - [B200](#b200-1)
  - [B300](#b300-1)
  - [GB300](#gb300-1)

## Cosmos3-Edge Reasoner

These tables report **Cosmos3-Edge** reasoner serving performance through **vLLM**. Unlike the Generator benchmarks, Reasoner workloads produce autoregressively generated text and measure time to first token (TTFT), end-to-end request latency, request throughput, and output-token throughput. Lower is better for latency metrics; higher is better for throughput.

All vLLM runs use the **`nvidia/Cosmos3-Edge`** checkpoint with one GPU. Reported client-side concurrency includes 1, 64, 128, and 256 where measured. The workloads vary output sequence length and video frame rate.

### RTX PRO 4500 Blackwell Server Edition

**Cache settings are unverified for this GPU.** Compare these measurements separately from runs with caching disabled. These historical tables keep the earlier layout.

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 165.79 | 8817.33 | 14702.20 | 29482.39 |
| Request Latency (ms) | 165.79 | 8817.33 | 14702.20 | 29482.39 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 6.00 | 6.55 | 6.55 | 6.52 |
| Output Token Throughput (Tok/s) | 6.00 | 6.55 | 6.55 | 6.52 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 371.67 | 20375.98 | 33812.45 | 68201.55 |
| Request Latency (ms) | 371.67 | 20375.98 | 33812.45 | 68201.55 |
| Request Count (requests) | 50 | 313 | 249 | 492 |
| Request Throughput (Req/s) | 2.68 | 2.77 | 2.76 | 2.71 |
| Output Token Throughput (Tok/s) | 2.68 | 2.77 | 2.76 | 2.71 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 166.86 | 6900.90 | 19625.83 | 45729.55 |
| Request Latency (ms) | 764.15 | 16667.01 | 29196.84 | 55749.62 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.31 | 3.73 | 3.74 | 3.70 |
| Output Token Throughput (Tok/s) | 130.63 | 372.40 | 373.98 | 369.87 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 374.93 | 23526.65 | 47550.99 | 101553.31 |
| Request Latency (ms) | 1041.29 | 33712.54 | 57641.53 | 111895.20 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.96 | 1.79 | 1.79 | 1.78 |
| Output Token Throughput (Tok/s) | 95.74 | 178.73 | 178.89 | 178.15 |

### RTX PRO 6000 Blackwell Server Edition

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 336.88 | 6673.95 | 11570.76 | 21894.63 |
| Request Latency (ms) | 336.88 | 6673.95 | 11570.76 | 21894.63 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.952 | 8.704 | 8.517 | 8.850 |
| Output Token Throughput (Tok/s) | 2.95 | 8.70 | 8.52 | 8.85 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 662.43 | 15802.84 | 26029.21 | 50309.18 |
| Request Latency (ms) | 662.43 | 15802.84 | 26029.21 | 50309.18 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.501 | 3.665 | 3.750 | 3.871 |
| Output Token Throughput (Tok/s) | 1.50 | 3.66 | 3.75 | 3.87 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 338.54 | 2121.00 | 5627.15 | 18886.70 |
| Request Latency (ms) | 707.33 | 9678.87 | 20470.51 | 40434.33 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.409 | 6.581 | 6.120 | 5.905 |
| Output Token Throughput (Tok/s) | 140.83 | 657.53 | 611.66 | 589.95 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 689.31 | 3545.98 | 19143.05 | 51594.47 |
| Request Latency (ms) | 1098.47 | 20705.68 | 40010.41 | 74350.61 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.907 | 3.067 | 2.995 | 2.966 |
| Output Token Throughput (Tok/s) | 90.49 | 306.25 | 298.99 | 296.33 |

### Embedded-Platform Eager Transformers

These preliminary measurements use raw Hugging Face Transformers in eager mode rather than vLLM. They are presented separately because their runtime, workloads, and metric definitions differ from the vLLM serving benchmarks above.

| Board | Specification | Input | Prompt Tokens | Prefill Throughput | Prefill Latency | Decode Throughput | End-to-End Latency |
|---|---|---|---:|---:|---:|---:|---:|
| Jetson AGX Thor T5000 | 128 GB / MAXN | Text | 1705 | 8717 Tok/s | 0.20 s | 37.3 Tok/s | 3.60 s |
| Jetson AGX Thor T5000 | 128 GB / MAXN | Image | 911 | 4845 Tok/s | 0.19 s | 42.6 Tok/s | 3.17 s |
| Jetson AGX Thor T5000 | 128 GB / MAXN | Video | 1263 | 6032 Tok/s | 0.21 s | 41.8 Tok/s | 3.25 s |
| Jetson AGX Thor T4000 | 64 GB / MAXN, 1530 MHz | Text | 1705 | 6519 Tok/s | 0.26 s | 34.1 Tok/s | 3.99 s |
| Jetson AGX Thor T4000 | 64 GB / MAXN, 1530 MHz | Image | 911 | 3471 Tok/s | 0.26 s | 40.3 Tok/s | 3.41 s |
| Jetson AGX Thor T4000 | 64 GB / MAXN, 1530 MHz | Video | 1263 | 4164 Tok/s | 0.30 s | 38.1 Tok/s | 3.64 s |
| Jetson Thor T3000 | 32 GB / 1100 MHz | Text | 1705 | 5230 Tok/s | 0.33 s | 29.7 Tok/s | 4.61 s |
| Jetson Thor T3000 | 32 GB / 1100 MHz | Image | 911 | 2710 Tok/s | 0.34 s | 36.3 Tok/s | 3.83 s |
| Jetson Thor T3000 | 32 GB / 1100 MHz | Video | 1263 | 3388 Tok/s | 0.37 s | 33.7 Tok/s | 4.14 s |
| Jetson Thor T2000 | 16 GB / 702 MHz, THOR_NANO | Text | 1705 | 2355 Tok/s | 0.72 s | 15.7 Tok/s | 8.80 s |
| Jetson Thor T2000 | 16 GB / 702 MHz, THOR_NANO | Image | 911 | 1233 Tok/s | 0.74 s | 19.6 Tok/s | 7.21 s |
| Jetson Thor T2000 | 16 GB / 702 MHz, THOR_NANO | Video | 1263 | 1543 Tok/s | 0.82 s | 18.0 Tok/s | 7.87 s |
| Jetson AGX Orin | 64 GB | Text | 1705 | 3260 Tok/s | 0.52 s | 12.3 Tok/s | 10.83 s |
| Jetson AGX Orin | 64 GB | Image | 911 | 1840 Tok/s | 0.50 s | 12.3 Tok/s | 10.81 s |
| Jetson AGX Orin | 64 GB | Video | 1263 | 2103 Tok/s | 0.60 s | 12.2 Tok/s | 10.97 s |

<sub>Notes:
1. Source: vLLM inference benchmarking for `nvidia/Cosmos3-Edge`; metrics were collected with one GPU at client-side concurrency levels of 1, 64, 128, and 256.
2. **Time To First Token (TTFT)** measures latency until the first output token is emitted. **Request Latency** is end-to-end time per request. For single-token outputs (Output 1), TTFT and request latency are identical.
3. **Request Throughput** is completed requests per second. **Output Token Throughput** is generated tokens per second. For Output 1 workloads, the two throughput values match.
4. Concurrency is the number of simultaneous client requests, not tensor-parallel GPU count.
5. Embedded-platform measurements use Hugging Face Transformers in eager mode and should not be compared directly with the vLLM serving results.</sub>

### Edge datacenter vLLM

All rows below use one GPU or integrated platform. The Thor sweep uses 30-second clips and includes concurrency 1 and 64. It is distinct from the eager Transformers measurements above. At 2 FPS, one output token and concurrency 256 on H20, the averages cover 511 valid replies out of 512 requests.

#### H20 (Edge)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 510.58 | 14667.37 | 24704.22 | 48600.09 |
| Request Latency (ms) | 510.58 | 14667.37 | 24704.22 | 48600.09 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.949 | 3.953 | 3.929 | 3.975 |
| Output Token Throughput (Tok/s) | 1.95 | 3.95 | 3.93 | 3.97 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1049.88 | 30951.34 | 51845.95 | 103013.40 |
| Request Latency (ms) | 1049.88 | 30951.34 | 51845.95 | 103013.40 |
| Request Count (requests) | 50 | 320 | 256 | 511 |
| Request Throughput (Req/s) | 0.948 | 1.869 | 1.867 | 1.867 |
| Output Token Throughput (Tok/s) | 0.95 | 1.87 | 1.87 | 1.87 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 511.45 | 6920.58 | 10006.37 | 34477.06 |
| Request Latency (ms) | 758.78 | 18568.45 | 37616.21 | 72583.33 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.314 | 3.439 | 3.375 | 3.331 |
| Output Token Throughput (Tok/s) | 131.33 | 343.66 | 337.27 | 332.86 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1050.64 | 10588.89 | 36193.78 | 96264.24 |
| Request Latency (ms) | 1330.07 | 39421.51 | 76075.57 | 139522.61 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.749 | 1.618 | 1.594 | 1.594 |
| Output Token Throughput (Tok/s) | 74.75 | 161.65 | 159.24 | 159.26 |

#### H100 80GB HBM3

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 316.13 | 8037.87 | 13462.24 | 28502.44 |
| Request Latency (ms) | 316.13 | 8037.87 | 13462.24 | 28502.44 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.129 | 7.222 | 7.287 | 6.869 |
| Output Token Throughput (Tok/s) | 3.13 | 7.22 | 7.29 | 6.87 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 621.88 | 18619.82 | 29988.04 | 61848.08 |
| Request Latency (ms) | 621.88 | 18619.82 | 29988.04 | 61848.08 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.596 | 3.107 | 3.240 | 3.132 |
| Output Token Throughput (Tok/s) | 1.60 | 3.11 | 3.24 | 3.13 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 301.69 | 7336.31 | 13461.43 | 26039.17 |
| Request Latency (ms) | 550.78 | 7917.50 | 14040.47 | 26675.54 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.808 | 7.378 | 7.136 | 7.466 |
| Output Token Throughput (Tok/s) | 180.70 | 737.02 | 713.07 | 746.14 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 618.08 | 17658.97 | 28955.30 | 58385.88 |
| Request Latency (ms) | 883.66 | 18093.56 | 29468.83 | 58870.79 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.125 | 3.203 | 3.313 | 3.282 |
| Output Token Throughput (Tok/s) | 112.41 | 319.85 | 331.02 | 327.92 |

#### H200 141GB HBM3e

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 295.27 | 8142.67 | 13672.32 | 26483.49 |
| Request Latency (ms) | 295.27 | 8142.67 | 13672.32 | 26483.49 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.361 | 7.123 | 7.174 | 7.375 |
| Output Token Throughput (Tok/s) | 3.36 | 7.12 | 7.17 | 7.38 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 621.85 | 17635.81 | 29747.85 | 59555.80 |
| Request Latency (ms) | 621.85 | 17635.81 | 29747.85 | 59555.80 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.596 | 3.283 | 3.258 | 3.262 |
| Output Token Throughput (Tok/s) | 1.60 | 3.28 | 3.26 | 3.26 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 308.28 | 7989.38 | 13626.27 | 27841.92 |
| Request Latency (ms) | 523.49 | 8404.71 | 14061.14 | 28264.38 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.901 | 6.940 | 7.109 | 6.974 |
| Output Token Throughput (Tok/s) | 190.05 | 693.24 | 710.11 | 696.97 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 627.03 | 16537.00 | 30238.57 | 64359.06 |
| Request Latency (ms) | 852.95 | 16920.45 | 30613.43 | 64729.17 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.166 | 3.429 | 3.189 | 3.004 |
| Output Token Throughput (Tok/s) | 116.41 | 342.53 | 318.52 | 299.89 |

#### H100 NVL (Edge)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 300.23 | 5563.71 | 11025.81 | 22433.01 |
| Request Latency (ms) | 300.23 | 5563.71 | 11025.81 | 22433.01 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.312 | 10.393 | 9.052 | 8.852 |
| Output Token Throughput (Tok/s) | 3.31 | 10.39 | 9.05 | 8.85 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 596.37 | 14679.06 | 25472.66 | 48883.86 |
| Request Latency (ms) | 596.37 | 14679.06 | 25472.66 | 48883.86 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.666 | 3.948 | 3.836 | 3.975 |
| Output Token Throughput (Tok/s) | 1.67 | 3.95 | 3.84 | 3.97 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 290.59 | 1753.92 | 4825.93 | 20614.57 |
| Request Latency (ms) | 539.91 | 7352.87 | 14808.09 | 28530.26 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.845 | 8.549 | 8.478 | 8.263 |
| Output Token Throughput (Tok/s) | 184.42 | 854.34 | 847.01 | 825.75 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 611.91 | 13681.84 | 24363.81 | 46573.27 |
| Request Latency (ms) | 873.88 | 15642.34 | 26624.59 | 53236.18 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.139 | 3.816 | 3.829 | 4.011 |
| Output Token Throughput (Tok/s) | 113.83 | 381.19 | 382.75 | 400.61 |

#### H200 NVL (Edge)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 284.99 | 6785.61 | 11125.04 | 23219.57 |
| Request Latency (ms) | 284.99 | 6785.61 | 11125.04 | 23219.57 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.487 | 8.567 | 8.882 | 8.488 |
| Output Token Throughput (Tok/s) | 3.49 | 8.57 | 8.88 | 8.49 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 567.99 | 14602.72 | 25726.79 | 51232.84 |
| Request Latency (ms) | 567.99 | 14602.72 | 25726.79 | 51232.84 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.749 | 3.972 | 3.809 | 3.807 |
| Output Token Throughput (Tok/s) | 1.75 | 3.97 | 3.81 | 3.81 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 285.65 | 5782.59 | 9649.88 | 22410.71 |
| Request Latency (ms) | 524.74 | 6714.82 | 10988.37 | 23381.16 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.898 | 8.940 | 9.503 | 8.685 |
| Output Token Throughput (Tok/s) | 189.66 | 893.57 | 949.57 | 867.94 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 562.46 | 14201.79 | 25724.53 | 51499.14 |
| Request Latency (ms) | 813.61 | 14832.16 | 26308.28 | 52091.76 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.223 | 3.934 | 3.728 | 3.773 |
| Output Token Throughput (Tok/s) | 122.12 | 393.02 | 372.23 | 376.92 |

### Edge enterprise vLLM

#### DGX Spark GB10

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 766.78 | 34305.82 | 59321.93 | 123736.37 |
| Request Latency (ms) | 766.78 | 34305.82 | 59321.93 | 123736.37 |
| Request Throughput (Req/s) | 1.300 | 1.688 | 1.642 | 1.577 |
| Output Token Throughput (Tok/s) | 1.30 | 1.69 | 1.64 | 1.58 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1515.80 | 73061.37 | 195807.28 | 297007.07 |
| Request Latency (ms) | 1515.80 | 73061.37 | 195807.28 | 297007.07 |
| Request Throughput (Req/s) | 0.659 | 0.791 | 0.509 | 0.650 |
| Output Token Throughput (Tok/s) | 0.66 | 0.79 | 0.51 | 0.65 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 748.53 | 23168.71 | 89330.90 | 185461.18 |
| Request Latency (ms) | 2648.09 | 64720.53 | 137014.41 | 230063.29 |
| Request Throughput (Req/s) | 0.377 | 0.968 | 0.828 | 0.917 |
| Output Token Throughput (Tok/s) | 37.71 | 96.73 | 82.73 | 91.61 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 2909.20 | 97069.07 | 204215.38 | 501856.57 |
| Request Latency (ms) | 5022.66 | 146791.83 | 251806.77 | 557661.12 |
| Request Throughput (Req/s) | 0.199 | 0.417 | 0.426 | 0.376 |
| Output Token Throughput (Tok/s) | 19.86 | 41.64 | 42.53 | 37.52 |

#### DGX Station GB300

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 186.21 | 7412.07 | 12436.16 | 24713.37 |
| Request Latency (ms) | 186.21 | 7412.07 | 12436.16 | 24713.37 |
| Request Throughput (Req/s) | 5.329 | 7.784 | 7.752 | 7.799 |
| Output Token Throughput (Tok/s) | 5.33 | 7.78 | 7.75 | 7.80 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 354.15 | 14652.65 | 24470.72 | 48972.79 |
| Request Latency (ms) | 354.15 | 14652.65 | 24470.72 | 48972.79 |
| Request Throughput (Req/s) | 2.809 | 3.937 | 3.936 | 3.934 |
| Output Token Throughput (Tok/s) | 2.81 | 3.94 | 3.94 | 3.93 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 189.08 | 7467.05 | 12664.83 | 24904.00 |
| Request Latency (ms) | 367.06 | 7681.21 | 12878.28 | 25128.74 |
| Request Throughput (Req/s) | 2.705 | 7.522 | 7.526 | 7.722 |
| Output Token Throughput (Tok/s) | 270.40 | 751.79 | 752.14 | 771.49 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 357.05 | 14265.86 | 24335.70 | 48091.42 |
| Request Latency (ms) | 537.92 | 14513.83 | 24582.15 | 48338.70 |
| Request Throughput (Req/s) | 1.850 | 3.980 | 3.936 | 3.983 |
| Output Token Throughput (Tok/s) | 184.93 | 397.46 | 393.10 | 397.89 |

#### RTX PRO 5000 72GB

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 375.38 | 12430.24 | 20553.67 | 41641.26 |
| Request Latency (ms) | 375.38 | 12430.24 | 20553.67 | 41641.26 |
| Request Throughput (Req/s) | 2.656 | 4.658 | 4.702 | 4.633 |
| Output Token Throughput (Tok/s) | 2.66 | 4.66 | 4.70 | 4.63 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 832.14 | 26713.41 | 44680.79 | 88946.27 |
| Request Latency (ms) | 832.14 | 26713.41 | 44680.79 | 88946.27 |
| Request Throughput (Req/s) | 1.197 | 2.166 | 2.164 | 2.168 |
| Output Token Throughput (Tok/s) | 1.20 | 2.17 | 2.16 | 2.17 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 378.71 | 3802.73 | 10963.67 | 38292.62 |
| Request Latency (ms) | 790.59 | 17354.06 | 34762.88 | 65159.68 |
| Request Throughput (Req/s) | 1.262 | 3.677 | 3.584 | 3.535 |
| Output Token Throughput (Tok/s) | 126.13 | 367.32 | 358.03 | 353.20 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 844.32 | 8686.21 | 39568.14 | 95282.59 |
| Request Latency (ms) | 1295.70 | 36782.29 | 67072.61 | 124338.25 |
| Request Throughput (Req/s) | 0.769 | 1.723 | 1.720 | 1.720 |
| Output Token Throughput (Tok/s) | 76.77 | 172.06 | 171.85 | 171.74 |

#### RTX PRO 6000 Blackwell Workstation Edition

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 293.89 | 8015.82 | 13591.96 | 28562.72 |
| Request Latency (ms) | 293.89 | 8015.82 | 13591.96 | 28562.72 |
| Request Throughput (Req/s) | 3.389 | 7.231 | 7.131 | 6.749 |
| Output Token Throughput (Tok/s) | 3.39 | 7.23 | 7.13 | 6.75 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 625.83 | 18088.44 | 30200.66 | 62919.90 |
| Request Latency (ms) | 625.83 | 18088.44 | 30200.66 | 62919.90 |
| Request Throughput (Req/s) | 1.590 | 3.191 | 3.193 | 3.063 |
| Output Token Throughput (Tok/s) | 1.59 | 3.19 | 3.19 | 3.06 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 302.91 | 2318.49 | 4995.91 | 19232.14 |
| Request Latency (ms) | 635.16 | 10064.80 | 20684.23 | 41629.54 |
| Request Throughput (Req/s) | 1.567 | 6.333 | 6.089 | 5.745 |
| Output Token Throughput (Tok/s) | 156.67 | 632.89 | 608.58 | 574.08 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 647.50 | 4732.92 | 22924.65 | 54693.29 |
| Request Latency (ms) | 1016.38 | 21908.15 | 41271.19 | 77688.84 |
| Request Throughput (Req/s) | 0.980 | 2.897 | 2.907 | 2.841 |
| Output Token Throughput (Tok/s) | 97.87 | 289.44 | 290.10 | 283.83 |

### Edge embedded vLLM

Thor T3000 is emulated on a T5000. GPU memory utilization is 0.6 on T5000, 0.5 on T3000 and 0.7 on Orin. The embedded vLLM and NIM tables show concurrency 1 and 64. Request Count shows valid replies. Metrics exclude empty replies.

#### Jetson AGX Thor T5000

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 679.54 | 28891.39 |
| Request Latency (ms) | 679.54 | 28891.39 |
| Request Count (requests) | 50 | 319 |
| Request Throughput (Req/s) | 1.468 | 1.997 |
| Output Token Throughput (Tok/s) | 1.47 | 2.00 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1441.43 | 64358.43 |
| Request Latency (ms) | 1441.43 | 64358.43 |
| Request Count (requests) | 50 | 313 |
| Request Throughput (Req/s) | 0.693 | 0.879 |
| Output Token Throughput (Tok/s) | 0.69 | 0.88 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 699.99 | 19288.30 |
| Request Latency (ms) | 2359.09 | 54177.26 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.423 | 1.154 |
| Output Token Throughput (Tok/s) | 42.34 | 115.33 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1457.49 | 69400.15 |
| Request Latency (ms) | 3308.07 | 105928.78 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.302 | 0.574 |
| Output Token Throughput (Tok/s) | 30.15 | 57.28 |

#### Jetson AGX Thor T3000 (emulated)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1115.87 | 52016.88 |
| Request Latency (ms) | 1115.87 | 52016.88 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.895 | 1.112 |
| Output Token Throughput (Tok/s) | 0.89 | 1.11 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 2452.86 | 120018.30 |
| Request Latency (ms) | 2452.86 | 120018.30 |
| Request Count (requests) | 50 | 311 |
| Request Throughput (Req/s) | 0.407 | 0.471 |
| Output Token Throughput (Tok/s) | 0.41 | 0.47 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1177.11 | 62550.21 |
| Request Latency (ms) | 3012.18 | 77419.23 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.332 | 0.768 |
| Output Token Throughput (Tok/s) | 33.11 | 76.69 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 2481.05 | 151441.52 |
| Request Latency (ms) | 4524.00 | 165352.37 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.221 | 0.354 |
| Output Token Throughput (Tok/s) | 22.06 | 35.32 |

#### Jetson AGX Orin 64GB

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1806.24 | 87544.37 |
| Request Latency (ms) | 1806.24 | 87544.37 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.553 | 0.661 |
| Output Token Throughput (Tok/s) | 0.55 | 0.66 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 3765.04 | 187991.75 |
| Request Latency (ms) | 3765.04 | 187991.75 |
| Request Count (requests) | 49 | 311 |
| Request Throughput (Req/s) | 0.260 | 0.299 |
| Output Token Throughput (Tok/s) | 0.26 | 0.30 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1876.46 | 49370.84 |
| Request Latency (ms) | 4316.32 | 136043.64 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.231 | 0.462 |
| Output Token Throughput (Tok/s) | 23.13 | 46.14 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 3779.86 | 181784.60 |
| Request Latency (ms) | 6520.19 | 276041.86 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.153 | 0.221 |
| Output Token Throughput (Tok/s) | 15.32 | 22.05 |

### Embedded NIM serving (BF16)

These measurements use NIM 2.2.0, video-token pruning rate 0.6 (`vidcom2`), one integrated platform, 50 input text tokens, a 30-second VP9 video at the stated FPS, and the requested output length. The runtime is distinct from the vLLM and eager Transformers tables.

**VP9 / CPU decoding**

The vLLM measurements on Orin use H.264. Both NIM request caches are disabled. Where Request Count is below the planned 50 or 320, metrics cover replies with content.

#### Jetson AGX Orin 64GB

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1144.67 | 63347.97 |
| Request Latency (ms) | 1144.67 | 63347.97 |
| Request Count (requests) | 50 | 318 |
| Request Throughput (Req/s) | 0.871 | 0.923 |
| Output Token Throughput (Tok/s) | 0.87 | 0.92 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 2329.54 | 129156.99 |
| Request Latency (ms) | 2329.54 | 129156.99 |
| Request Count (requests) | 50 | 319 |
| Request Throughput (Req/s) | 0.429 | 0.450 |
| Output Token Throughput (Tok/s) | 0.43 | 0.45 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1147.28 | 13420.69 |
| Request Latency (ms) | 2428.66 | 82220.70 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.411 | 0.771 |
| Output Token Throughput (Tok/s) | 41.12 | 76.95 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 2338.29 | 61155.37 |
| Request Latency (ms) | 3797.83 | 161341.93 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.263 | 0.390 |
| Output Token Throughput (Tok/s) | 26.24 | 38.98 |

## Cosmos3-Nano Reasoner

These tables report **Cosmos3-Nano** reasoner serving performance through **vLLM**. Unlike the generator sections, Reasoner benchmarks measure **text understanding and generation latency** - time to first token (TTFT) in milliseconds, end-to-end request latency in milliseconds, and token throughput under concurrent load - not diffusion sampling time. Workloads vary output sequence length and video frame rate to reflect common captioning, VQA, and video-understanding request profiles.

All runs use the **`nvidia/Cosmos3-Nano`** checkpoint. Metrics are collected with the AIPerf client at client-side concurrency levels of 1, 64, 128, and 256. Each GPU section below covers four workloads (Input 50 / Output 1 or 100 / Video 1 or 2 FPS). Lower is better for latency metrics; higher is better for throughput.

Each datacenter configuration uses one GPU. The datacenter RTX PRO 6000 is the Server Edition. The [enterprise results](#nano-enterprise-vllm) cover the Workstation Edition.

### RTX PRO 6000 Blackwell

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 266.70 | 7820.62 | 13063.67 | 26138.89 |
| Request Latency (ms) | 266.70 | 7820.62 | 13063.67 | 26138.89 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.726 | 7.426 | 7.450 | 7.400 |
| Output Token Throughput (Tok/s) | 3.73 | 7.43 | 7.45 | 7.40 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 473.68 | 16210.15 | 27049.96 | 54258.01 |
| Request Latency (ms) | 473.68 | 16210.15 | 27049.96 | 54258.01 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.102 | 3.569 | 3.582 | 3.562 |
| Output Token Throughput (Tok/s) | 2.10 | 3.57 | 3.58 | 3.56 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 266.36 | 3771.87 | 6100.01 | 17343.90 |
| Request Latency (ms) | 1457.83 | 11354.98 | 22634.20 | 47506.91 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.685 | 5.619 | 5.602 | 5.186 |
| Output Token Throughput (Tok/s) | 68.50 | 561.82 | 560.22 | 517.46 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 501.35 | 4976.69 | 16983.31 | 55348.06 |
| Request Latency (ms) | 1720.65 | 22711.27 | 47765.12 | 90265.43 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.581 | 2.806 | 2.586 | 2.516 |
| Output Token Throughput (Tok/s) | 57.88 | 280.61 | 258.58 | 251.64 |

### H20

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 490.81 | 19132.04 | 31879.52 | 63305.32 |
| Request Latency (ms) | 490.81 | 19132.04 | 31879.52 | 63305.32 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.028 | 3.039 | 3.053 | 3.056 |
| Output Token Throughput (Tok/s) | 2.03 | 3.04 | 3.05 | 3.06 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 913.86 | 38723.30 | 64819.74 | 129142.76 |
| Request Latency (ms) | 913.86 | 38723.30 | 64819.74 | 129142.76 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.092 | 1.496 | 1.496 | 1.498 |
| Output Token Throughput (Tok/s) | 1.09 | 1.50 | 1.50 | 1.50 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 490.23 | 11538.92 | 15528.25 | 35837.91 |
| Request Latency (ms) | 1135.99 | 23365.72 | 46467.84 | 91883.23 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.879 | 2.736 | 2.744 | 2.709 |
| Output Token Throughput (Tok/s) | 87.85 | 273.51 | 274.45 | 270.86 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 891.25 | 13518.90 | 34985.84 | 106164.46 |
| Request Latency (ms) | 1554.89 | 46498.39 | 92267.67 | 170441.95 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.642 | 1.374 | 1.356 | 1.347 |
| Output Token Throughput (Tok/s) | 64.20 | 137.39 | 135.56 | 134.72 |

### H100 NVL

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 233.75 | 6630.60 | 11216.68 | 22198.11 |
| Request Latency (ms) | 233.75 | 6630.60 | 11216.68 | 22198.11 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.247 | 8.769 | 8.705 | 8.712 |
| Output Token Throughput (Tok/s) | 4.25 | 8.77 | 8.70 | 8.71 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 415.23 | 13496.37 | 22731.28 | 45198.27 |
| Request Latency (ms) | 415.23 | 13496.37 | 22731.28 | 45198.27 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.397 | 4.285 | 4.263 | 4.266 |
| Output Token Throughput (Tok/s) | 2.40 | 4.28 | 4.26 | 4.27 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 234.38 | 3873.73 | 5109.85 | 13503.63 |
| Request Latency (ms) | 887.06 | 8901.16 | 17422.90 | 34072.27 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.125 | 7.173 | 7.295 | 7.235 |
| Output Token Throughput (Tok/s) | 112.39 | 717.28 | 729.44 | 723.40 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 421.76 | 5832.90 | 13182.83 | 39722.51 |
| Request Latency (ms) | 1082.08 | 17394.30 | 34026.22 | 63033.47 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.922 | 3.668 | 3.638 | 3.612 |
| Output Token Throughput (Tok/s) | 92.23 | 366.77 | 363.79 | 361.18 |

### H200 NVL

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 212.07 | 4897.95 | 8253.88 | 16455.99 |
| Request Latency (ms) | 212.07 | 4897.95 | 8253.88 | 16455.99 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.676 | 11.861 | 11.824 | 11.768 |
| Output Token Throughput (Tok/s) | 4.68 | 11.86 | 11.82 | 11.77 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 381.90 | 10098.61 | 16924.03 | 33867.02 |
| Request Latency (ms) | 381.90 | 10098.61 | 16924.03 | 33867.02 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.605 | 5.732 | 5.728 | 5.702 |
| Output Token Throughput (Tok/s) | 2.61 | 5.73 | 5.73 | 5.70 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 212.96 | 3104.95 | 3631.63 | 6564.13 |
| Request Latency (ms) | 819.99 | 6713.11 | 12679.09 | 25183.04 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.217 | 9.506 | 10.014 | 10.047 |
| Output Token Throughput (Tok/s) | 121.65 | 950.61 | 1001.41 | 1004.51 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 382.38 | 5772.10 | 7542.07 | 22983.44 |
| Request Latency (ms) | 996.31 | 13063.36 | 25188.73 | 48329.93 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.002 | 4.882 | 5.022 | 4.997 |
| Output Token Throughput (Tok/s) | 100.18 | 488.00 | 502.15 | 499.68 |

### H100 80GB HBM3 (SXM)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 222.32 | 4580.43 | 7784.86 | 15419.59 |
| Request Latency (ms) | 222.32 | 4580.43 | 7784.86 | 15419.59 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.456 | 12.702 | 12.579 | 12.627 |
| Output Token Throughput (Tok/s) | 4.46 | 12.70 | 12.58 | 12.63 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 380.01 | 9297.34 | 15687.92 | 31094.35 |
| Request Latency (ms) | 380.01 | 9297.34 | 15687.92 | 31094.35 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.616 | 6.228 | 6.188 | 6.224 |
| Output Token Throughput (Tok/s) | 2.62 | 6.23 | 6.19 | 6.22 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 233.00 | 2496.38 | 3523.64 | 11034.50 |
| Request Latency (ms) | 932.63 | 6493.08 | 12197.71 | 22894.69 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.069 | 9.803 | 10.373 | 10.405 |
| Output Token Throughput (Tok/s) | 106.94 | 980.16 | 1037.33 | 1040.43 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 381.65 | 4107.85 | 10966.01 | 29304.93 |
| Request Latency (ms) | 1092.73 | 12330.12 | 23080.05 | 42433.82 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.913 | 5.168 | 5.178 | 5.206 |
| Output Token Throughput (Tok/s) | 91.31 | 516.78 | 517.75 | 520.64 |

### H200 141GB HBM3

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 221.83 | 4603.63 | 7731.02 | 15523.32 |
| Request Latency (ms) | 221.83 | 4603.63 | 7731.02 | 15523.32 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.462 | 12.633 | 12.674 | 12.516 |
| Output Token Throughput (Tok/s) | 4.46 | 12.63 | 12.67 | 12.52 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 396.35 | 9269.22 | 15766.28 | 31334.17 |
| Request Latency (ms) | 396.35 | 9269.22 | 15766.28 | 31334.17 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.508 | 6.252 | 6.161 | 6.177 |
| Output Token Throughput (Tok/s) | 2.51 | 6.25 | 6.16 | 6.18 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 222.37 | 2075.70 | 3775.38 | 7487.71 |
| Request Latency (ms) | 761.02 | 6023.01 | 11715.59 | 23366.59 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.310 | 10.226 | 10.819 | 10.770 |
| Output Token Throughput (Tok/s) | 130.99 | 1022.45 | 1081.89 | 1076.98 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 387.14 | 5553.54 | 6173.21 | 21195.17 |
| Request Latency (ms) | 932.74 | 11992.99 | 23062.03 | 44457.15 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.069 | 5.318 | 5.484 | 5.440 |
| Output Token Throughput (Tok/s) | 106.93 | 531.76 | 548.41 | 544.09 |

### B200

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 175.67 | 2753.99 | 5148.81 | 10283.35 |
| Request Latency (ms) | 175.67 | 2753.99 | 5148.81 | 10283.35 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 5.639 | 21.238 | 19.810 | 19.641 |
| Output Token Throughput (Tok/s) | 5.64 | 21.24 | 19.81 | 19.64 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 289.64 | 5372.01 | 9489.39 | 19633.02 |
| Request Latency (ms) | 289.64 | 5372.01 | 9489.39 | 19633.02 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.429 | 10.785 | 10.378 | 10.074 |
| Output Token Throughput (Tok/s) | 3.43 | 10.78 | 10.38 | 10.07 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 179.78 | 1957.68 | 4049.01 | 8141.59 |
| Request Latency (ms) | 601.54 | 4094.71 | 6994.86 | 13294.61 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.656 | 15.325 | 15.880 | 16.590 |
| Output Token Throughput (Tok/s) | 165.64 | 1532.46 | 1587.98 | 1659.02 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 295.59 | 3033.43 | 6155.10 | 13440.46 |
| Request Latency (ms) | 734.50 | 6899.84 | 12529.45 | 25442.63 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.358 | 8.885 | 9.327 | 9.491 |
| Output Token Throughput (Tok/s) | 135.75 | 888.43 | 932.66 | 949.13 |

### B300

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 159.55 | 3078.80 | 5232.55 | 11479.72 |
| Request Latency (ms) | 159.55 | 3078.80 | 5232.55 | 11479.72 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 6.221 | 19.205 | 19.711 | 17.416 |
| Output Token Throughput (Tok/s) | 6.22 | 19.20 | 19.71 | 17.42 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 265.94 | 5581.66 | 9375.93 | 21123.78 |
| Request Latency (ms) | 265.94 | 5581.66 | 9375.93 | 21123.78 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.744 | 10.500 | 10.174 | 9.293 |
| Output Token Throughput (Tok/s) | 3.74 | 10.50 | 10.17 | 9.29 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 158.02 | 1979.67 | 4097.07 | 9021.36 |
| Request Latency (ms) | 546.04 | 3854.04 | 6712.62 | 13285.09 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.825 | 15.976 | 15.802 | 16.457 |
| Output Token Throughput (Tok/s) | 182.52 | 1597.45 | 1580.24 | 1645.61 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 292.14 | 3669.14 | 4711.71 | 18842.92 |
| Request Latency (ms) | 696.09 | 7079.77 | 12726.17 | 22515.33 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.432 | 8.925 | 9.748 | 8.990 |
| Output Token Throughput (Tok/s) | 143.23 | 892.37 | 974.79 | 898.94 |

### GB300

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 171.86 | 5738.53 | 9779.66 | 18754.89 |
| Request Latency (ms) | 171.86 | 5738.53 | 9779.66 | 18754.89 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 5.783 | 10.065 | 9.899 | 10.311 |
| Output Token Throughput (Tok/s) | 5.78 | 10.06 | 9.90 | 10.31 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 304.67 | 11297.62 | 18506.22 | 36559.69 |
| Request Latency (ms) | 304.67 | 11297.62 | 18506.22 | 36559.69 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.267 | 5.105 | 5.216 | 5.272 |
| Output Token Throughput (Tok/s) | 3.27 | 5.11 | 5.22 | 5.27 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 170.61 | 5126.22 | 9664.61 | 19480.50 |
| Request Latency (ms) | 556.53 | 5803.45 | 10339.95 | 20158.87 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.791 | 10.068 | 9.566 | 9.692 |
| Output Token Throughput (Tok/s) | 179.07 | 1006.75 | 956.55 | 969.18 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 303.19 | 10763.45 | 18092.03 | 37645.85 |
| Request Latency (ms) | 699.54 | 11368.53 | 18695.36 | 38245.59 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.426 | 5.095 | 5.207 | 5.060 |
| Output Token Throughput (Tok/s) | 142.60 | 509.46 | 520.67 | 505.94 |

<sub>Notes:
1. Source: vLLM inference benchmarking for `nvidia/Cosmos3-Nano`; AIPerf client was used as the benchmarking tool.
2. Hardware: results are grouped by GPU product. Latencies are averages over the measured requests.
3. **Time To First Token (TTFT)** measures latency until the first output token is emitted. **Request Latency** is end-to-end time per request. For single-token outputs (Output 1), TTFT and request latency are identical.
4. **Request Throughput** is completed requests per second. **Output Token Throughput** is generated tokens per second (for Output 1 workloads, the two throughputs match).
5. Concurrency is the number of simultaneous client requests issued by AIPerf, not tensor-parallel GPU count.</sub>

### Nano enterprise vLLM

#### DGX Spark GB10

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 946.26 | 42201.51 | 68686.63 | 137651.66 |
| Request Latency (ms) | 946.26 | 42201.51 | 68686.63 | 137651.66 |
| Request Throughput (Req/s) | 1.055 | 1.370 | 1.407 | 1.401 |
| Output Token Throughput (Tok/s) | 1.05 | 1.37 | 1.41 | 1.40 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1695.61 | 101435.09 | 145408.44 | 293506.12 |
| Request Latency (ms) | 1695.61 | 101435.09 | 145408.44 | 293506.12 |
| Request Throughput (Req/s) | 0.589 | 0.579 | 0.670 | 0.660 |
| Output Token Throughput (Tok/s) | 0.59 | 0.58 | 0.67 | 0.66 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 923.39 | 9246.16 | 64755.74 | 195251.37 |
| Request Latency (ms) | 7558.42 | 77882.14 | 159737.26 | 298948.09 |
| Request Throughput (Req/s) | 0.132 | 0.814 | 0.757 | 0.745 |
| Output Token Throughput (Tok/s) | 13.23 | 81.37 | 75.66 | 74.47 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1664.34 | 60130.02 | 194276.27 | 457025.60 |
| Request Latency (ms) | 8361.85 | 168318.64 | 300064.95 | 568729.10 |
| Request Throughput (Req/s) | 0.120 | 0.373 | 0.374 | 0.369 |
| Output Token Throughput (Tok/s) | 11.95 | 37.29 | 37.36 | 36.88 |

#### DGX Station GB300

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 165.16 | 5585.27 | 9519.57 | 18977.57 |
| Request Latency (ms) | 165.16 | 5585.27 | 9519.57 | 18977.57 |
| Request Throughput (Req/s) | 6.013 | 10.337 | 10.164 | 10.178 |
| Output Token Throughput (Tok/s) | 6.01 | 10.34 | 10.16 | 10.18 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 291.76 | 10857.66 | 18356.31 | 35774.92 |
| Request Latency (ms) | 291.76 | 10857.66 | 18356.31 | 35774.92 |
| Request Throughput (Req/s) | 3.410 | 5.320 | 5.266 | 5.389 |
| Output Token Throughput (Tok/s) | 3.41 | 5.32 | 5.27 | 5.39 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 165.92 | 5149.83 | 9098.55 | 18614.54 |
| Request Latency (ms) | 571.79 | 5880.21 | 9841.96 | 19354.94 |
| Request Throughput (Req/s) | 1.744 | 9.955 | 10.070 | 10.105 |
| Output Token Throughput (Tok/s) | 174.38 | 995.40 | 1007.03 | 1010.53 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 290.16 | 10475.20 | 18092.81 | 35937.93 |
| Request Latency (ms) | 706.44 | 11113.10 | 18730.00 | 36577.95 |
| Request Throughput (Req/s) | 1.412 | 5.220 | 5.207 | 5.295 |
| Output Token Throughput (Tok/s) | 141.21 | 521.95 | 520.68 | 529.52 |

#### RTX PRO 5000 72GB

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 319.53 | 15206.25 | 25275.73 | 50789.23 |
| Request Latency (ms) | 319.53 | 15206.25 | 25275.73 | 50789.23 |
| Request Throughput (Req/s) | 3.119 | 3.819 | 3.838 | 3.807 |
| Output Token Throughput (Tok/s) | 3.12 | 3.82 | 3.84 | 3.81 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 681.83 | 31179.94 | 52210.33 | 104025.47 |
| Request Latency (ms) | 681.83 | 31179.94 | 52210.33 | 104025.47 |
| Request Throughput (Req/s) | 1.464 | 1.857 | 1.857 | 1.858 |
| Output Token Throughput (Tok/s) | 1.46 | 1.86 | 1.86 | 1.86 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 332.60 | 5134.45 | 11042.95 | 42608.57 |
| Request Latency (ms) | 1714.76 | 20443.09 | 40961.36 | 78993.90 |
| Request Throughput (Req/s) | 0.583 | 3.124 | 3.105 | 2.992 |
| Output Token Throughput (Tok/s) | 58.26 | 312.42 | 310.51 | 299.23 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 679.35 | 7494.74 | 42006.51 | 106697.07 |
| Request Latency (ms) | 2092.72 | 41705.74 | 79119.33 | 146486.35 |
| Request Throughput (Req/s) | 0.477 | 1.531 | 1.498 | 1.489 |
| Output Token Throughput (Tok/s) | 47.75 | 153.05 | 149.77 | 148.86 |

#### RTX PRO 6000 Blackwell Workstation Edition

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 217.95 | 8671.98 | 14433.16 | 29298.74 |
| Request Latency (ms) | 217.95 | 8671.98 | 14433.16 | 29298.74 |
| Request Throughput (Req/s) | 4.565 | 6.689 | 6.724 | 6.579 |
| Output Token Throughput (Tok/s) | 4.56 | 6.69 | 6.72 | 6.58 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 443.98 | 18184.67 | 30173.30 | 61416.15 |
| Request Latency (ms) | 443.98 | 18184.67 | 30173.30 | 61416.15 |
| Request Throughput (Req/s) | 2.246 | 3.179 | 3.200 | 3.139 |
| Output Token Throughput (Tok/s) | 2.25 | 3.18 | 3.20 | 3.14 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 222.84 | 3213.75 | 6234.76 | 19058.03 |
| Request Latency (ms) | 1324.65 | 12210.62 | 24311.53 | 51618.57 |
| Request Throughput (Req/s) | 0.754 | 5.228 | 5.223 | 4.785 |
| Output Token Throughput (Tok/s) | 75.41 | 522.76 | 522.19 | 478.45 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 443.04 | 5011.52 | 18458.11 | 60187.58 |
| Request Latency (ms) | 1570.09 | 25124.12 | 51551.82 | 97870.03 |
| Request Throughput (Req/s) | 0.636 | 2.538 | 2.402 | 2.328 |
| Output Token Throughput (Tok/s) | 63.62 | 253.85 | 240.22 | 232.77 |

## Cosmos3-Super Reasoner

These tables report **Cosmos3-Super** reasoner serving performance through **vLLM**. Unlike the generator sections, Reasoner benchmarks measure **text understanding and generation latency** - time to first token (TTFT) in milliseconds, end-to-end request latency in milliseconds, and token throughput under concurrent load - not diffusion sampling time. Workloads vary output sequence length and video frame rate to reflect common captioning, VQA, and video-understanding request profiles.

All runs use the **`nvidia/Cosmos3-Super`** checkpoint. Metrics are collected with the AIPerf client at client-side concurrency levels of 1, 64, 128, and 256. Each GPU section below covers four workloads (Input 50 / Output 1 or 100 / Video 1 or 2 FPS). Lower is better for latency metrics; higher is better for throughput.

GPU counts indicate tensor parallelism. Rates are totals for the listed configuration.

### RTX PRO 6000 Blackwell

**1 GPU** · Server Edition

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 606.84 | 26939.34 | 44922.38 | 89813.23 |
| Request Latency (ms) | 606.84 | 26939.34 | 44922.38 | 89813.23 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.643 | 2.156 | 2.163 | 2.152 |
| Output Token Throughput (Tok/s) | 1.64 | 2.16 | 2.16 | 2.15 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1163.64 | 55313.05 | 92914.73 | 184742.21 |
| Request Latency (ms) | 1163.64 | 55313.05 | 92914.73 | 184742.21 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.858 | 1.047 | 1.043 | 1.046 |
| Output Token Throughput (Tok/s) | 0.86 | 1.05 | 1.04 | 1.05 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 613.00 | 24721.58 | 55743.48 | 121642.93 |
| Request Latency (ms) | 5301.20 | 42051.93 | 72987.34 | 139157.80 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.189 | 1.439 | 1.432 | 1.450 |
| Output Token Throughput (Tok/s) | 18.86 | 143.81 | 143.12 | 144.92 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1143.39 | 60436.22 | 116661.35 | 241873.10 |
| Request Latency (ms) | 5878.68 | 78773.18 | 134858.98 | 260491.05 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.170 | 0.760 | 0.757 | 0.761 |
| Output Token Throughput (Tok/s) | 17.00 | 75.96 | 75.65 | 76.08 |

### H20

**8 GPUs**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 356.27 | 10796.36 | 18216.69 | 35929.03 |
| Request Latency (ms) | 356.27 | 10796.36 | 18216.69 | 35929.03 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.788 | 5.382 | 5.352 | 5.386 |
| Output Token Throughput (Tok/s) | 2.79 | 5.38 | 5.35 | 5.39 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 668.92 | 21883.24 | 36714.60 | 72747.05 |
| Request Latency (ms) | 668.92 | 21883.24 | 36714.60 | 72747.05 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.490 | 2.647 | 2.646 | 2.660 |
| Output Token Throughput (Tok/s) | 1.49 | 2.65 | 2.65 | 2.66 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 357.36 | 6811.12 | 12995.10 | 18619.69 |
| Request Latency (ms) | 917.59 | 13532.63 | 26236.60 | 51136.58 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.087 | 4.723 | 4.859 | 4.975 |
| Output Token Throughput (Tok/s) | 108.54 | 471.68 | 484.78 | 497.05 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 657.16 | 13289.89 | 18502.70 | 46869.19 |
| Request Latency (ms) | 1234.32 | 26420.07 | 51417.76 | 97272.29 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.808 | 2.419 | 2.475 | 2.503 |
| Output Token Throughput (Tok/s) | 80.84 | 241.80 | 247.42 | 250.26 |

### H100 NVL

**8 GPUs**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 476.77 | 19302.64 | 32458.75 | 64386.61 |
| Request Latency (ms) | 476.77 | 19302.64 | 32458.75 | 64386.61 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.090 | 3.009 | 2.997 | 3.003 |
| Output Token Throughput (Tok/s) | 2.09 | 3.01 | 3.00 | 3.00 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 930.93 | 38384.82 | 65029.38 | 130093.85 |
| Request Latency (ms) | 930.93 | 38384.82 | 65029.38 | 130093.85 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.072 | 1.509 | 1.495 | 1.492 |
| Output Token Throughput (Tok/s) | 1.07 | 1.51 | 1.50 | 1.49 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 479.13 | 8071.65 | 14819.64 | 26661.04 |
| Request Latency (ms) | 1669.21 | 24524.13 | 46761.35 | 89510.12 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.598 | 2.574 | 2.658 | 2.802 |
| Output Token Throughput (Tok/s) | 59.64 | 256.84 | 265.62 | 280.00 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 913.95 | 13789.22 | 27640.49 | 81397.27 |
| Request Latency (ms) | 2110.35 | 45938.88 | 89622.26 | 167907.02 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.473 | 1.370 | 1.380 | 1.426 |
| Output Token Throughput (Tok/s) | 47.26 | 137.00 | 137.92 | 142.52 |

### H200 NVL

**8 GPUs**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 347.13 | 9421.71 | 15868.06 | 31387.04 |
| Request Latency (ms) | 347.13 | 9421.71 | 15868.06 | 31387.04 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.864 | 6.167 | 6.149 | 6.159 |
| Output Token Throughput (Tok/s) | 2.86 | 6.17 | 6.15 | 6.16 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 610.25 | 19188.25 | 32531.02 | 63393.20 |
| Request Latency (ms) | 610.25 | 19188.25 | 32531.02 | 63393.20 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.628 | 3.021 | 2.999 | 3.050 |
| Output Token Throughput (Tok/s) | 1.63 | 3.02 | 3.00 | 3.05 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 351.74 | 4129.75 | 7842.33 | 12389.28 |
| Request Latency (ms) | 1491.94 | 13503.37 | 24642.27 | 45770.47 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.669 | 4.614 | 4.916 | 5.345 |
| Output Token Throughput (Tok/s) | 66.88 | 461.03 | 491.36 | 534.29 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 613.29 | 7012.02 | 14405.54 | 39742.40 |
| Request Latency (ms) | 1749.61 | 24385.76 | 46234.02 | 83004.79 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.571 | 2.537 | 2.576 | 2.806 |
| Output Token Throughput (Tok/s) | 57.06 | 253.53 | 257.11 | 280.45 |

### H100 80GB HBM3 (SXM)

**8 GPUs**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 232.03 | 3740.31 | 6593.46 | 13051.01 |
| Request Latency (ms) | 232.03 | 3740.31 | 6593.46 | 13051.01 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.270 | 15.581 | 15.079 | 15.126 |
| Output Token Throughput (Tok/s) | 4.27 | 15.58 | 15.08 | 15.13 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 424.86 | 7458.51 | 12655.64 | 25224.93 |
| Request Latency (ms) | 424.86 | 7458.51 | 12655.64 | 25224.93 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.342 | 7.779 | 7.724 | 7.725 |
| Output Token Throughput (Tok/s) | 2.34 | 7.78 | 7.72 | 7.72 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 231.99 | 2727.27 | 5180.77 | 9798.72 |
| Request Latency (ms) | 800.54 | 5511.98 | 10084.16 | 17577.92 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.245 | 11.575 | 12.539 | 13.037 |
| Output Token Throughput (Tok/s) | 124.32 | 1155.93 | 1251.97 | 1301.11 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 397.19 | 5031.73 | 8790.27 | 16634.80 |
| Request Latency (ms) | 971.86 | 9942.31 | 18291.75 | 33504.38 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.026 | 6.415 | 6.921 | 7.222 |
| Output Token Throughput (Tok/s) | 102.61 | 640.94 | 691.66 | 721.86 |

### H200 141GB HBM3

**8 GPUs**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 224.18 | 3662.00 | 6476.88 | 12798.26 |
| Request Latency (ms) | 224.18 | 3662.00 | 6476.88 | 12798.26 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.419 | 15.912 | 15.369 | 15.435 |
| Output Token Throughput (Tok/s) | 4.42 | 15.91 | 15.37 | 15.43 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 378.48 | 7157.90 | 12277.63 | 24262.81 |
| Request Latency (ms) | 378.48 | 7157.90 | 12277.63 | 24262.81 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.627 | 8.098 | 7.969 | 8.017 |
| Output Token Throughput (Tok/s) | 2.63 | 8.10 | 7.97 | 8.02 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 226.29 | 1839.49 | 5064.08 | 9468.16 |
| Request Latency (ms) | 721.47 | 5344.49 | 9702.30 | 17138.15 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.382 | 11.860 | 12.869 | 13.515 |
| Output Token Throughput (Tok/s) | 138.05 | 1184.55 | 1284.90 | 1350.02 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 420.00 | 4795.61 | 9225.38 | 15971.20 |
| Request Latency (ms) | 922.26 | 9348.18 | 17937.76 | 32034.81 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.081 | 6.824 | 7.068 | 7.579 |
| Output Token Throughput (Tok/s) | 108.12 | 681.89 | 706.73 | 757.76 |

### B200

**1 GPU**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 278.60 | 7928.08 | 13727.85 | 27169.37 |
| Request Latency (ms) | 278.60 | 7928.08 | 13727.85 | 27169.37 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.567 | 7.359 | 7.136 | 7.167 |
| Output Token Throughput (Tok/s) | 3.57 | 7.36 | 7.14 | 7.17 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 517.56 | 16388.96 | 27335.26 | 55390.48 |
| Request Latency (ms) | 517.56 | 16388.96 | 27335.26 | 55390.48 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.918 | 3.544 | 3.566 | 3.502 |
| Output Token Throughput (Tok/s) | 1.92 | 3.54 | 3.57 | 3.50 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 283.56 | 5044.06 | 8427.93 | 19997.87 |
| Request Latency (ms) | 1642.08 | 10844.31 | 20049.78 | 39211.14 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.608 | 5.886 | 6.331 | 6.101 |
| Output Token Throughput (Tok/s) | 60.79 | 588.15 | 632.91 | 609.88 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 507.60 | 6998.69 | 18597.17 | 50140.78 |
| Request Latency (ms) | 1883.13 | 20176.15 | 38162.97 | 71808.12 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.530 | 3.160 | 3.144 | 3.086 |
| Output Token Throughput (Tok/s) | 52.94 | 315.61 | 314.29 | 308.50 |

### B300

**1 GPU**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 242.24 | 7563.68 | 12846.37 | 25430.30 |
| Request Latency (ms) | 242.24 | 7563.68 | 12846.37 | 25430.30 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.109 | 7.719 | 7.662 | 7.667 |
| Output Token Throughput (Tok/s) | 4.11 | 7.72 | 7.66 | 7.67 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 486.75 | 15793.59 | 25991.47 | 51702.12 |
| Request Latency (ms) | 486.75 | 15793.59 | 25991.47 | 51702.12 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.049 | 3.669 | 3.742 | 3.751 |
| Output Token Throughput (Tok/s) | 2.05 | 3.67 | 3.74 | 3.75 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 257.48 | 4613.59 | 7516.97 | 12035.29 |
| Request Latency (ms) | 1577.65 | 10374.80 | 19508.13 | 37470.23 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.633 | 6.152 | 6.508 | 6.758 |
| Output Token Throughput (Tok/s) | 63.26 | 614.90 | 650.74 | 675.31 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 496.81 | 5765.84 | 10635.09 | 34760.28 |
| Request Latency (ms) | 1833.46 | 19221.03 | 37247.96 | 70042.47 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.545 | 3.317 | 3.395 | 3.437 |
| Output Token Throughput (Tok/s) | 54.47 | 331.58 | 339.34 | 343.33 |

### GB300

**1 GPU**

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 243.30 | 6554.72 | 11114.83 | 21772.10 |
| Request Latency (ms) | 243.30 | 6554.72 | 11114.83 | 21772.10 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.093 | 8.864 | 8.804 | 8.913 |
| Output Token Throughput (Tok/s) | 4.09 | 8.86 | 8.80 | 8.91 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 450.26 | 13297.06 | 22528.11 | 44477.14 |
| Request Latency (ms) | 450.26 | 13297.06 | 22528.11 | 44477.14 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.213 | 4.355 | 4.304 | 4.346 |
| Output Token Throughput (Tok/s) | 2.21 | 4.35 | 4.30 | 4.35 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 246.06 | 2814.59 | 5243.29 | 8723.36 |
| Request Latency (ms) | 1538.81 | 9096.46 | 16694.83 | 32025.41 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.649 | 7.011 | 7.599 | 7.897 |
| Output Token Throughput (Tok/s) | 64.92 | 700.78 | 759.50 | 789.16 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 468.05 | 5669.30 | 8803.89 | 29401.21 |
| Request Latency (ms) | 1775.92 | 17014.70 | 32406.50 | 60937.73 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.561 | 3.746 | 3.899 | 3.968 |
| Output Token Throughput (Tok/s) | 56.04 | 373.83 | 389.80 | 396.63 |

<sub>Notes:
1. Source: vLLM inference benchmarking for `nvidia/Cosmos3-Super`; AIPerf client was used as the benchmarking tool.
2. Hardware: results are grouped by GPU product. Latencies are averages over the measured requests.
3. **Time To First Token (TTFT)** measures latency until the first output token is emitted. **Request Latency** is end-to-end time per request. For single-token outputs (Output 1), TTFT and request latency are identical.
4. **Request Throughput** is completed requests per second. **Output Token Throughput** is generated tokens per second (for Output 1 workloads, the two throughputs match).
5. Concurrency is the number of simultaneous client requests issued by AIPerf, not tensor-parallel GPU count.</sub>
