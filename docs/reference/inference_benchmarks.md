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

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 336.88 | 336.88 | — | 2.952 | 2.95 |
| 1 | 1 | 64 | 320 / 320 | 6673.95 | 6673.95 | — | 8.704 | 8.70 |
| 1 | 1 | 128 | 256 / 256 | 11570.76 | 11570.76 | — | 8.517 | 8.52 |
| 1 | 1 | 256 | 512 / 512 | 21894.63 | 21894.63 | — | 8.850 | 8.85 |
| 1 | 100 | 1 | 50 / 50 | 338.54 | 707.33 | 3.73 | 1.409 | 140.83 |
| 1 | 100 | 64 | 320 / 320 | 2121.00 | 9678.87 | 76.41 | 6.581 | 657.53 |
| 1 | 100 | 128 | 256 / 256 | 5627.15 | 20470.51 | 150.03 | 6.120 | 611.66 |
| 1 | 100 | 256 | 512 / 512 | 18886.70 | 40434.33 | 217.87 | 5.905 | 589.95 |
| 2 | 1 | 1 | 50 / 50 | 662.43 | 662.43 | — | 1.501 | 1.50 |
| 2 | 1 | 64 | 320 / 320 | 15802.84 | 15802.84 | — | 3.665 | 3.66 |
| 2 | 1 | 128 | 256 / 256 | 26029.21 | 26029.21 | — | 3.750 | 3.75 |
| 2 | 1 | 256 | 512 / 512 | 50309.18 | 50309.18 | — | 3.871 | 3.87 |
| 2 | 100 | 1 | 50 / 50 | 689.31 | 1098.47 | 4.14 | 0.907 | 90.49 |
| 2 | 100 | 64 | 320 / 320 | 3545.98 | 20705.68 | 173.58 | 3.067 | 306.25 |
| 2 | 100 | 128 | 256 / 256 | 19143.05 | 40010.41 | 211.16 | 2.995 | 298.99 |
| 2 | 100 | 256 | 512 / 512 | 51594.47 | 74350.61 | 230.10 | 2.966 | 296.33 |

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

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 510.58 | 510.58 | — | 1.949 | 1.95 |
| 1 | 1 | 64 | 320 / 320 | 14667.37 | 14667.37 | — | 3.953 | 3.95 |
| 1 | 1 | 128 | 256 / 256 | 24704.22 | 24704.22 | — | 3.929 | 3.93 |
| 1 | 1 | 256 | 512 / 512 | 48600.09 | 48600.09 | — | 3.975 | 3.97 |
| 1 | 100 | 1 | 50 / 50 | 511.45 | 758.78 | 2.50 | 1.314 | 131.33 |
| 1 | 100 | 64 | 320 / 320 | 6920.58 | 18568.45 | 117.75 | 3.439 | 343.66 |
| 1 | 100 | 128 | 256 / 256 | 10006.37 | 37616.21 | 279.04 | 3.375 | 337.27 |
| 1 | 100 | 256 | 512 / 512 | 34477.06 | 72583.33 | 385.20 | 3.331 | 332.86 |
| 2 | 1 | 1 | 50 / 50 | 1049.88 | 1049.88 | — | 0.948 | 0.95 |
| 2 | 1 | 64 | 320 / 320 | 30951.34 | 30951.34 | — | 1.869 | 1.87 |
| 2 | 1 | 128 | 256 / 256 | 51845.95 | 51845.95 | — | 1.867 | 1.87 |
| 2 | 1 | 256 | 511 / 512 | 103013.40 | 103013.40 | — | 1.867 | 1.87 |
| 2 | 100 | 1 | 50 / 50 | 1050.64 | 1330.07 | 2.83 | 0.749 | 74.75 |
| 2 | 100 | 64 | 320 / 320 | 10588.89 | 39421.51 | 291.61 | 1.618 | 161.65 |
| 2 | 100 | 128 | 256 / 256 | 36193.78 | 76075.57 | 403.25 | 1.594 | 159.24 |
| 2 | 100 | 256 | 512 / 512 | 96264.24 | 139522.61 | 437.41 | 1.594 | 159.26 |

#### H100 80GB HBM3

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 316.13 | 316.13 | — | 3.129 | 3.13 |
| 1 | 1 | 64 | 320 / 320 | 8037.87 | 8037.87 | — | 7.222 | 7.22 |
| 1 | 1 | 128 | 256 / 256 | 13462.24 | 13462.24 | — | 7.287 | 7.29 |
| 1 | 1 | 256 | 512 / 512 | 28502.44 | 28502.44 | — | 6.869 | 6.87 |
| 1 | 100 | 1 | 50 / 50 | 301.69 | 550.78 | 2.52 | 1.808 | 180.70 |
| 1 | 100 | 64 | 320 / 320 | 7336.31 | 7917.50 | 5.88 | 7.378 | 737.02 |
| 1 | 100 | 128 | 256 / 256 | 13461.43 | 14040.47 | 5.85 | 7.136 | 713.07 |
| 1 | 100 | 256 | 512 / 512 | 26039.17 | 26675.54 | 6.43 | 7.466 | 746.14 |
| 2 | 1 | 1 | 50 / 50 | 621.88 | 621.88 | — | 1.596 | 1.60 |
| 2 | 1 | 64 | 320 / 320 | 18619.82 | 18619.82 | — | 3.107 | 3.11 |
| 2 | 1 | 128 | 256 / 256 | 29988.04 | 29988.04 | — | 3.240 | 3.24 |
| 2 | 1 | 256 | 512 / 512 | 61848.08 | 61848.08 | — | 3.132 | 3.13 |
| 2 | 100 | 1 | 50 / 50 | 618.08 | 883.66 | 2.69 | 1.125 | 112.41 |
| 2 | 100 | 64 | 320 / 320 | 17658.97 | 18093.56 | 4.40 | 3.203 | 319.85 |
| 2 | 100 | 128 | 256 / 256 | 28955.30 | 29468.83 | 5.19 | 3.313 | 331.02 |
| 2 | 100 | 256 | 512 / 512 | 58385.88 | 58870.79 | 4.90 | 3.282 | 327.92 |

#### H200 141GB HBM3e

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 295.27 | 295.27 | — | 3.361 | 3.36 |
| 1 | 1 | 64 | 320 / 320 | 8142.67 | 8142.67 | — | 7.123 | 7.12 |
| 1 | 1 | 128 | 256 / 256 | 13672.32 | 13672.32 | — | 7.174 | 7.17 |
| 1 | 1 | 256 | 512 / 512 | 26483.49 | 26483.49 | — | 7.375 | 7.38 |
| 1 | 100 | 1 | 50 / 50 | 308.28 | 523.49 | 2.17 | 1.901 | 190.05 |
| 1 | 100 | 64 | 320 / 320 | 7989.38 | 8404.71 | 4.20 | 6.940 | 693.24 |
| 1 | 100 | 128 | 256 / 256 | 13626.27 | 14061.14 | 4.40 | 7.109 | 710.11 |
| 1 | 100 | 256 | 512 / 512 | 27841.92 | 28264.38 | 4.27 | 6.974 | 696.97 |
| 2 | 1 | 1 | 50 / 50 | 621.85 | 621.85 | — | 1.596 | 1.60 |
| 2 | 1 | 64 | 320 / 320 | 17635.81 | 17635.81 | — | 3.283 | 3.28 |
| 2 | 1 | 128 | 256 / 256 | 29747.85 | 29747.85 | — | 3.258 | 3.26 |
| 2 | 1 | 256 | 512 / 512 | 59555.80 | 59555.80 | — | 3.262 | 3.26 |
| 2 | 100 | 1 | 50 / 50 | 627.03 | 852.95 | 2.29 | 1.166 | 116.41 |
| 2 | 100 | 64 | 320 / 320 | 16537.00 | 16920.45 | 3.88 | 3.429 | 342.53 |
| 2 | 100 | 128 | 256 / 256 | 30238.57 | 30613.43 | 3.79 | 3.189 | 318.52 |
| 2 | 100 | 256 | 512 / 512 | 64359.06 | 64729.17 | 3.74 | 3.004 | 299.89 |

#### H100 NVL (Edge)

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 300.23 | 300.23 | — | 3.312 | 3.31 |
| 1 | 1 | 64 | 320 / 320 | 5563.71 | 5563.71 | — | 10.393 | 10.39 |
| 1 | 1 | 128 | 256 / 256 | 11025.81 | 11025.81 | — | 9.052 | 9.05 |
| 1 | 1 | 256 | 512 / 512 | 22433.01 | 22433.01 | — | 8.852 | 8.85 |
| 1 | 100 | 1 | 50 / 50 | 290.59 | 539.91 | 2.52 | 1.845 | 184.42 |
| 1 | 100 | 64 | 320 / 320 | 1753.92 | 7352.87 | 56.59 | 8.549 | 854.34 |
| 1 | 100 | 128 | 256 / 256 | 4825.93 | 14808.09 | 100.93 | 8.478 | 847.01 |
| 1 | 100 | 256 | 512 / 512 | 20614.57 | 28530.26 | 80.01 | 8.263 | 825.75 |
| 2 | 1 | 1 | 50 / 50 | 596.37 | 596.37 | — | 1.666 | 1.67 |
| 2 | 1 | 64 | 320 / 320 | 14679.06 | 14679.06 | — | 3.948 | 3.95 |
| 2 | 1 | 128 | 256 / 256 | 25472.66 | 25472.66 | — | 3.836 | 3.84 |
| 2 | 1 | 256 | 512 / 512 | 48883.86 | 48883.86 | — | 3.975 | 3.97 |
| 2 | 100 | 1 | 50 / 50 | 611.91 | 873.88 | 2.65 | 1.139 | 113.83 |
| 2 | 100 | 64 | 320 / 320 | 13681.84 | 15642.34 | 19.83 | 3.816 | 381.19 |
| 2 | 100 | 128 | 256 / 256 | 24363.81 | 26624.59 | 22.85 | 3.829 | 382.75 |
| 2 | 100 | 256 | 512 / 512 | 46573.27 | 53236.18 | 67.37 | 4.011 | 400.61 |

#### H200 NVL (Edge)

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 284.99 | 284.99 | — | 3.487 | 3.49 |
| 1 | 1 | 64 | 320 / 320 | 6785.61 | 6785.61 | — | 8.567 | 8.57 |
| 1 | 1 | 128 | 256 / 256 | 11125.04 | 11125.04 | — | 8.882 | 8.88 |
| 1 | 1 | 256 | 512 / 512 | 23219.57 | 23219.57 | — | 8.488 | 8.49 |
| 1 | 100 | 1 | 50 / 50 | 285.65 | 524.74 | 2.42 | 1.898 | 189.66 |
| 1 | 100 | 64 | 320 / 320 | 5782.59 | 6714.82 | 9.42 | 8.940 | 893.57 |
| 1 | 100 | 128 | 256 / 256 | 9649.88 | 10988.37 | 13.53 | 9.503 | 949.57 |
| 1 | 100 | 256 | 512 / 512 | 22410.71 | 23381.16 | 9.81 | 8.685 | 867.94 |
| 2 | 1 | 1 | 50 / 50 | 567.99 | 567.99 | — | 1.749 | 1.75 |
| 2 | 1 | 64 | 320 / 320 | 14602.72 | 14602.72 | — | 3.972 | 3.97 |
| 2 | 1 | 128 | 256 / 256 | 25726.79 | 25726.79 | — | 3.809 | 3.81 |
| 2 | 1 | 256 | 512 / 512 | 51232.84 | 51232.84 | — | 3.807 | 3.81 |
| 2 | 100 | 1 | 50 / 50 | 562.46 | 813.61 | 2.54 | 1.223 | 122.12 |
| 2 | 100 | 64 | 320 / 320 | 14201.79 | 14832.16 | 6.37 | 3.934 | 393.02 |
| 2 | 100 | 128 | 256 / 256 | 25724.53 | 26308.28 | 5.91 | 3.728 | 372.23 |
| 2 | 100 | 256 | 512 / 512 | 51499.14 | 52091.76 | 5.99 | 3.773 | 376.92 |

### Edge enterprise vLLM

#### DGX Spark GB10

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 766.78 | 766.78 | — | 1.300 | 1.30 |
| 1 | 1 | 64 | 34305.82 | 34305.82 | — | 1.688 | 1.69 |
| 1 | 1 | 128 | 59321.93 | 59321.93 | — | 1.642 | 1.64 |
| 1 | 1 | 256 | 123736.37 | 123736.37 | — | 1.577 | 1.58 |
| 1 | 100 | 1 | 748.53 | 2648.09 | 19.19 | 0.377 | 37.71 |
| 1 | 100 | 64 | 23168.71 | 64720.53 | 419.92 | 0.968 | 96.73 |
| 1 | 100 | 128 | 89330.90 | 137014.41 | 482.07 | 0.828 | 82.73 |
| 1 | 100 | 256 | 185461.18 | 230063.29 | 451.07 | 0.917 | 91.61 |
| 2 | 1 | 1 | 1515.80 | 1515.80 | — | 0.659 | 0.66 |
| 2 | 1 | 64 | 73061.37 | 73061.37 | — | 0.791 | 0.79 |
| 2 | 1 | 128 | 195807.28 | 195807.28 | — | 0.509 | 0.51 |
| 2 | 1 | 256 | 297007.07 | 297007.07 | — | 0.650 | 0.65 |
| 2 | 100 | 1 | 2909.20 | 5022.66 | 21.38 | 0.199 | 19.86 |
| 2 | 100 | 64 | 97069.07 | 146791.83 | 502.88 | 0.417 | 41.64 |
| 2 | 100 | 128 | 204215.38 | 251806.77 | 481.36 | 0.426 | 42.53 |
| 2 | 100 | 256 | 501856.57 | 557661.12 | 564.19 | 0.376 | 37.52 |

#### DGX Station GB300

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 186.21 | 186.21 | — | 5.329 | 5.33 |
| 1 | 1 | 64 | 7412.07 | 7412.07 | — | 7.784 | 7.78 |
| 1 | 1 | 128 | 12436.16 | 12436.16 | — | 7.752 | 7.75 |
| 1 | 1 | 256 | 24713.37 | 24713.37 | — | 7.799 | 7.80 |
| 1 | 100 | 1 | 189.08 | 367.06 | 1.80 | 2.705 | 270.40 |
| 1 | 100 | 64 | 7467.05 | 7681.21 | 2.16 | 7.522 | 751.79 |
| 1 | 100 | 128 | 12664.83 | 12878.28 | 2.16 | 7.526 | 752.14 |
| 1 | 100 | 256 | 24904.00 | 25128.74 | 2.27 | 7.722 | 771.49 |
| 2 | 1 | 1 | 354.15 | 354.15 | — | 2.809 | 2.81 |
| 2 | 1 | 64 | 14652.65 | 14652.65 | — | 3.937 | 3.94 |
| 2 | 1 | 128 | 24470.72 | 24470.72 | — | 3.936 | 3.94 |
| 2 | 1 | 256 | 48972.79 | 48972.79 | — | 3.934 | 3.93 |
| 2 | 100 | 1 | 357.05 | 537.92 | 1.83 | 1.850 | 184.93 |
| 2 | 100 | 64 | 14265.86 | 14513.83 | 2.51 | 3.980 | 397.46 |
| 2 | 100 | 128 | 24335.70 | 24582.15 | 2.49 | 3.936 | 393.10 |
| 2 | 100 | 256 | 48091.42 | 48338.70 | 2.50 | 3.983 | 397.89 |

#### RTX PRO 5000 72GB

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 375.38 | 375.38 | — | 2.656 | 2.66 |
| 1 | 1 | 64 | 12430.24 | 12430.24 | — | 4.658 | 4.66 |
| 1 | 1 | 128 | 20553.67 | 20553.67 | — | 4.702 | 4.70 |
| 1 | 1 | 256 | 41641.26 | 41641.26 | — | 4.633 | 4.63 |
| 1 | 100 | 1 | 378.71 | 790.59 | 4.16 | 1.262 | 126.13 |
| 1 | 100 | 64 | 3802.73 | 17354.06 | 137.02 | 3.677 | 367.32 |
| 1 | 100 | 128 | 10963.67 | 34762.88 | 240.70 | 3.584 | 358.03 |
| 1 | 100 | 256 | 38292.62 | 65159.68 | 271.60 | 3.535 | 353.20 |
| 2 | 1 | 1 | 832.14 | 832.14 | — | 1.197 | 1.20 |
| 2 | 1 | 64 | 26713.41 | 26713.41 | — | 2.166 | 2.17 |
| 2 | 1 | 128 | 44680.79 | 44680.79 | — | 2.164 | 2.16 |
| 2 | 1 | 256 | 88946.27 | 88946.27 | — | 2.168 | 2.17 |
| 2 | 100 | 1 | 844.32 | 1295.70 | 4.57 | 0.769 | 76.77 |
| 2 | 100 | 64 | 8686.21 | 36782.29 | 284.22 | 1.723 | 172.06 |
| 2 | 100 | 128 | 39568.14 | 67072.61 | 278.13 | 1.720 | 171.85 |
| 2 | 100 | 256 | 95282.59 | 124338.25 | 293.95 | 1.720 | 171.74 |

#### RTX PRO 6000 Blackwell Workstation Edition

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 293.89 | 293.89 | — | 3.389 | 3.39 |
| 1 | 1 | 64 | 8015.82 | 8015.82 | — | 7.231 | 7.23 |
| 1 | 1 | 128 | 13591.96 | 13591.96 | — | 7.131 | 7.13 |
| 1 | 1 | 256 | 28562.72 | 28562.72 | — | 6.749 | 6.75 |
| 1 | 100 | 1 | 302.91 | 635.16 | 3.36 | 1.567 | 156.67 |
| 1 | 100 | 64 | 2318.49 | 10064.80 | 78.30 | 6.333 | 632.89 |
| 1 | 100 | 128 | 4995.91 | 20684.23 | 158.57 | 6.089 | 608.58 |
| 1 | 100 | 256 | 19232.14 | 41629.54 | 226.42 | 5.745 | 574.08 |
| 2 | 1 | 1 | 625.83 | 625.83 | — | 1.590 | 1.59 |
| 2 | 1 | 64 | 18088.44 | 18088.44 | — | 3.191 | 3.19 |
| 2 | 1 | 128 | 30200.66 | 30200.66 | — | 3.193 | 3.19 |
| 2 | 1 | 256 | 62919.90 | 62919.90 | — | 3.063 | 3.06 |
| 2 | 100 | 1 | 647.50 | 1016.38 | 3.73 | 0.980 | 97.87 |
| 2 | 100 | 64 | 4732.92 | 21908.15 | 173.67 | 2.897 | 289.44 |
| 2 | 100 | 128 | 22924.65 | 41271.19 | 185.68 | 2.907 | 290.10 |
| 2 | 100 | 256 | 54693.29 | 77688.84 | 232.50 | 2.841 | 283.83 |

### Edge embedded vLLM

Thor T3000 is emulated on a T5000. The memory fraction is the vLLM GPU memory utilization setting. The embedded vLLM and NIM tables show concurrency 1 and 64. Counts show valid replies out of attempted requests. Metrics exclude empty replies.

#### Jetson AGX Thor T5000

| FPS | Output tokens | Concurrency | Memory fraction | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0.6 | 50 / 50 | 679.54 | 679.54 | — | 1.468 | 1.47 |
| 1 | 1 | 64 | 0.6 | 319 / 320 | 28891.39 | 28891.39 | — | 1.997 | 2.00 |
| 1 | 100 | 1 | 0.6 | 50 / 50 | 699.99 | 2359.09 | 16.76 | 0.423 | 42.34 |
| 1 | 100 | 64 | 0.6 | 320 / 320 | 19288.30 | 54177.26 | 352.73 | 1.154 | 115.33 |
| 2 | 1 | 1 | 0.6 | 50 / 50 | 1441.43 | 1441.43 | — | 0.693 | 0.69 |
| 2 | 1 | 64 | 0.6 | 313 / 320 | 64358.43 | 64358.43 | — | 0.879 | 0.88 |
| 2 | 100 | 1 | 0.6 | 50 / 50 | 1457.49 | 3308.07 | 18.72 | 0.302 | 30.15 |
| 2 | 100 | 64 | 0.6 | 320 / 320 | 69400.15 | 105928.78 | 369.44 | 0.574 | 57.28 |

#### Jetson AGX Thor T3000 (emulated)

| FPS | Output tokens | Concurrency | Memory fraction | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0.5 | 50 / 50 | 1115.87 | 1115.87 | — | 0.895 | 0.89 |
| 1 | 1 | 64 | 0.5 | 320 / 320 | 52016.88 | 52016.88 | — | 1.112 | 1.11 |
| 1 | 100 | 1 | 0.5 | 50 / 50 | 1177.11 | 3012.18 | 18.56 | 0.332 | 33.11 |
| 1 | 100 | 64 | 0.5 | 320 / 320 | 62550.21 | 77419.23 | 150.32 | 0.768 | 76.69 |
| 2 | 1 | 1 | 0.5 | 50 / 50 | 2452.86 | 2452.86 | — | 0.407 | 0.41 |
| 2 | 1 | 64 | 0.5 | 311 / 320 | 120018.30 | 120018.30 | — | 0.471 | 0.47 |
| 2 | 100 | 1 | 0.5 | 50 / 50 | 2481.05 | 4524.00 | 20.66 | 0.221 | 22.06 |
| 2 | 100 | 64 | 0.5 | 320 / 320 | 151441.52 | 165352.37 | 140.66 | 0.354 | 35.32 |

#### Jetson AGX Orin 64GB

| FPS | Output tokens | Concurrency | Memory fraction | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0.7 | 50 / 50 | 1806.24 | 1806.24 | — | 0.553 | 0.55 |
| 1 | 1 | 64 | 0.7 | 320 / 320 | 87544.37 | 87544.37 | — | 0.661 | 0.66 |
| 1 | 100 | 1 | 0.7 | 50 / 50 | 1876.46 | 4316.32 | 24.66 | 0.231 | 23.13 |
| 1 | 100 | 64 | 0.7 | 320 / 320 | 49370.84 | 136043.64 | 876.18 | 0.462 | 46.14 |
| 2 | 1 | 1 | 0.7 | 49 / 50 | 3765.04 | 3765.04 | — | 0.260 | 0.26 |
| 2 | 1 | 64 | 0.7 | 311 / 320 | 187991.75 | 187991.75 | — | 0.299 | 0.30 |
| 2 | 100 | 1 | 0.7 | 50 / 50 | 3779.86 | 6520.19 | 27.70 | 0.153 | 15.32 |
| 2 | 100 | 64 | 0.7 | 320 / 320 | 181784.60 | 276041.86 | 953.48 | 0.221 | 22.05 |

### Embedded NIM serving (BF16)

These measurements use NIM 2.2.0, video-token pruning rate 0.6 (`vidcom2`), one integrated platform, 50 input text tokens, a 30-second VP9 video at the stated FPS, and the requested output length. The runtime is distinct from the vLLM and eager Transformers tables.

**VP9 / CPU decoding**

The vLLM measurements on Orin use H.264. Both NIM request caches are disabled. Partial runs report metrics for replies with content. Reported / planned gives the request counts.

#### Jetson AGX Orin 64GB

| FPS | Output tokens | Concurrency | Reported / planned | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s | Run note |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 | 50 / 50 | 1144.67 | 1144.67 | — | 0.871 | 0.87 | — |
| 1 | 1 | 64 | 318 / 320 | 63347.97 | 63347.97 | — | 0.923 | 0.92 | Partial |
| 1 | 100 | 1 | 50 / 50 | 1147.28 | 2428.66 | 12.95 | 0.411 | 41.12 | — |
| 1 | 100 | 64 | 320 / 320 | 13420.69 | 82220.70 | 696.21 | 0.771 | 76.95 | — |
| 2 | 1 | 1 | 50 / 50 | 2329.54 | 2329.54 | — | 0.429 | 0.43 | — |
| 2 | 1 | 64 | 319 / 320 | 129156.99 | 129156.99 | — | 0.450 | 0.45 | Partial |
| 2 | 100 | 1 | 50 / 50 | 2338.29 | 3797.83 | 14.78 | 0.263 | 26.24 | — |
| 2 | 100 | 64 | 320 / 320 | 61155.37 | 161341.93 | 1012.64 | 0.390 | 38.98 | — |

## Cosmos3-Nano Reasoner

These tables report **Cosmos3-Nano** reasoner serving performance through **vLLM**. Unlike the generator sections, Reasoner benchmarks measure **text understanding and generation latency** - time to first token (TTFT) in milliseconds, end-to-end request latency in milliseconds, and token throughput under concurrent load - not diffusion sampling time. Workloads vary output sequence length and video frame rate to reflect common captioning, VQA, and video-understanding request profiles.

All runs use the **`nvidia/Cosmos3-Nano`** checkpoint. Metrics are collected with the AIPerf client at client-side concurrency levels of 1, 64, 128, and 256. Each GPU section below covers four workloads (Input 50 / Output 1 or 100 / Video 1 or 2 FPS). Lower is better for latency metrics; higher is better for throughput.

Each datacenter configuration uses one GPU. The datacenter RTX PRO 6000 is the Server Edition. The [enterprise results](#nano-enterprise-vllm) cover the Workstation Edition.

### RTX PRO 6000 Blackwell

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 266.70 | 266.70 | — | 3.726 | 3.73 |
| 1 | 1 | 64 | 320 / 320 | 7820.62 | 7820.62 | — | 7.426 | 7.43 |
| 1 | 1 | 128 | 256 / 256 | 13063.67 | 13063.67 | — | 7.450 | 7.45 |
| 1 | 1 | 256 | 512 / 512 | 26138.89 | 26138.89 | — | 7.400 | 7.40 |
| 1 | 100 | 1 | 50 / 50 | 266.36 | 1457.83 | 12.04 | 0.685 | 68.50 |
| 1 | 100 | 64 | 320 / 320 | 3771.87 | 11354.98 | 76.60 | 5.619 | 561.82 |
| 1 | 100 | 128 | 256 / 256 | 6100.01 | 22634.20 | 167.01 | 5.602 | 560.22 |
| 1 | 100 | 256 | 512 / 512 | 17343.90 | 47506.91 | 307.66 | 5.186 | 517.46 |
| 2 | 1 | 1 | 50 / 50 | 473.68 | 473.68 | — | 2.102 | 2.10 |
| 2 | 1 | 64 | 320 / 320 | 16210.15 | 16210.15 | — | 3.569 | 3.57 |
| 2 | 1 | 128 | 256 / 256 | 27049.96 | 27049.96 | — | 3.582 | 3.58 |
| 2 | 1 | 256 | 512 / 512 | 54258.01 | 54258.01 | — | 3.562 | 3.56 |
| 2 | 100 | 1 | 50 / 50 | 501.35 | 1720.65 | 12.36 | 0.581 | 57.88 |
| 2 | 100 | 64 | 320 / 320 | 4976.69 | 22711.27 | 179.14 | 2.806 | 280.61 |
| 2 | 100 | 128 | 256 / 256 | 16983.31 | 47765.12 | 310.93 | 2.586 | 258.58 |
| 2 | 100 | 256 | 512 / 512 | 55348.06 | 90265.43 | 352.70 | 2.516 | 251.64 |

### H20

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 490.81 | 490.81 | — | 2.028 | 2.03 |
| 1 | 1 | 64 | 320 / 320 | 19132.04 | 19132.04 | — | 3.039 | 3.04 |
| 1 | 1 | 128 | 256 / 256 | 31879.52 | 31879.52 | — | 3.053 | 3.05 |
| 1 | 1 | 256 | 512 / 512 | 63305.32 | 63305.32 | — | 3.056 | 3.06 |
| 1 | 100 | 1 | 50 / 50 | 490.23 | 1135.99 | 6.52 | 0.879 | 87.85 |
| 1 | 100 | 64 | 320 / 320 | 11538.92 | 23365.72 | 119.48 | 2.736 | 273.51 |
| 1 | 100 | 128 | 256 / 256 | 15528.25 | 46467.84 | 312.52 | 2.744 | 274.45 |
| 1 | 100 | 256 | 512 / 512 | 35837.91 | 91883.23 | 566.19 | 2.709 | 270.86 |
| 2 | 1 | 1 | 50 / 50 | 913.86 | 913.86 | — | 1.092 | 1.09 |
| 2 | 1 | 64 | 320 / 320 | 38723.30 | 38723.30 | — | 1.496 | 1.50 |
| 2 | 1 | 128 | 256 / 256 | 64819.74 | 64819.74 | — | 1.496 | 1.50 |
| 2 | 1 | 256 | 512 / 512 | 129142.76 | 129142.76 | — | 1.498 | 1.50 |
| 2 | 100 | 1 | 50 / 50 | 891.25 | 1554.89 | 6.70 | 0.642 | 64.20 |
| 2 | 100 | 64 | 320 / 320 | 13518.90 | 46498.39 | 333.22 | 1.374 | 137.39 |
| 2 | 100 | 128 | 256 / 256 | 34985.84 | 92267.67 | 578.63 | 1.356 | 135.56 |
| 2 | 100 | 256 | 512 / 512 | 106164.46 | 170441.95 | 649.27 | 1.347 | 134.72 |

### H100 NVL

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 233.75 | 233.75 | — | 4.247 | 4.25 |
| 1 | 1 | 64 | 320 / 320 | 6630.60 | 6630.60 | — | 8.769 | 8.77 |
| 1 | 1 | 128 | 256 / 256 | 11216.68 | 11216.68 | — | 8.705 | 8.70 |
| 1 | 1 | 256 | 512 / 512 | 22198.11 | 22198.11 | — | 8.712 | 8.71 |
| 1 | 100 | 1 | 50 / 50 | 234.38 | 887.06 | 6.60 | 1.125 | 112.39 |
| 1 | 100 | 64 | 320 / 320 | 3873.73 | 8901.16 | 50.78 | 7.173 | 717.28 |
| 1 | 100 | 128 | 256 / 256 | 5109.85 | 17422.90 | 124.38 | 7.295 | 729.44 |
| 1 | 100 | 256 | 512 / 512 | 13503.63 | 34072.27 | 207.78 | 7.235 | 723.40 |
| 2 | 1 | 1 | 50 / 50 | 415.23 | 415.23 | — | 2.397 | 2.40 |
| 2 | 1 | 64 | 320 / 320 | 13496.37 | 13496.37 | — | 4.285 | 4.28 |
| 2 | 1 | 128 | 256 / 256 | 22731.28 | 22731.28 | — | 4.263 | 4.26 |
| 2 | 1 | 256 | 512 / 512 | 45198.27 | 45198.27 | — | 4.266 | 4.27 |
| 2 | 100 | 1 | 50 / 50 | 421.76 | 1082.08 | 6.67 | 0.922 | 92.23 |
| 2 | 100 | 64 | 320 / 320 | 5832.90 | 17394.30 | 116.79 | 3.668 | 366.77 |
| 2 | 100 | 128 | 256 / 256 | 13182.83 | 34026.22 | 210.54 | 3.638 | 363.79 |
| 2 | 100 | 256 | 512 / 512 | 39722.51 | 63033.47 | 235.47 | 3.612 | 361.18 |

### H200 NVL

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 212.07 | 212.07 | — | 4.676 | 4.68 |
| 1 | 1 | 64 | 320 / 320 | 4897.95 | 4897.95 | — | 11.861 | 11.86 |
| 1 | 1 | 128 | 256 / 256 | 8253.88 | 8253.88 | — | 11.824 | 11.82 |
| 1 | 1 | 256 | 512 / 512 | 16455.99 | 16455.99 | — | 11.768 | 11.77 |
| 1 | 100 | 1 | 50 / 50 | 212.96 | 819.99 | 6.13 | 1.217 | 121.65 |
| 1 | 100 | 64 | 320 / 320 | 3104.95 | 6713.11 | 36.45 | 9.506 | 950.61 |
| 1 | 100 | 128 | 256 / 256 | 3631.63 | 12679.09 | 91.39 | 10.014 | 1001.41 |
| 1 | 100 | 256 | 512 / 512 | 6564.13 | 25183.04 | 188.10 | 10.047 | 1004.51 |
| 2 | 1 | 1 | 50 / 50 | 381.90 | 381.90 | — | 2.605 | 2.61 |
| 2 | 1 | 64 | 320 / 320 | 10098.61 | 10098.61 | — | 5.732 | 5.73 |
| 2 | 1 | 128 | 256 / 256 | 16924.03 | 16924.03 | — | 5.728 | 5.73 |
| 2 | 1 | 256 | 512 / 512 | 33867.02 | 33867.02 | — | 5.702 | 5.70 |
| 2 | 100 | 1 | 50 / 50 | 382.38 | 996.31 | 6.20 | 1.002 | 100.18 |
| 2 | 100 | 64 | 320 / 320 | 5772.10 | 13063.36 | 73.68 | 4.882 | 488.00 |
| 2 | 100 | 128 | 256 / 256 | 7542.07 | 25188.73 | 178.29 | 5.022 | 502.15 |
| 2 | 100 | 256 | 512 / 512 | 22983.44 | 48329.93 | 256.03 | 4.997 | 499.68 |

### H100 80GB HBM3 (SXM)

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 222.32 | 222.32 | — | 4.456 | 4.46 |
| 1 | 1 | 64 | 320 / 320 | 4580.43 | 4580.43 | — | 12.702 | 12.70 |
| 1 | 1 | 128 | 256 / 256 | 7784.86 | 7784.86 | — | 12.579 | 12.58 |
| 1 | 1 | 256 | 512 / 512 | 15419.59 | 15419.59 | — | 12.627 | 12.63 |
| 1 | 100 | 1 | 50 / 50 | 233.00 | 932.63 | 7.07 | 1.069 | 106.94 |
| 1 | 100 | 64 | 320 / 320 | 2496.38 | 6493.08 | 40.37 | 9.803 | 980.16 |
| 1 | 100 | 128 | 256 / 256 | 3523.64 | 12197.71 | 87.62 | 10.373 | 1037.33 |
| 1 | 100 | 256 | 512 / 512 | 11034.50 | 22894.69 | 119.81 | 10.405 | 1040.43 |
| 2 | 1 | 1 | 50 / 50 | 380.01 | 380.01 | — | 2.616 | 2.62 |
| 2 | 1 | 64 | 320 / 320 | 9297.34 | 9297.34 | — | 6.228 | 6.23 |
| 2 | 1 | 128 | 256 / 256 | 15687.92 | 15687.92 | — | 6.188 | 6.19 |
| 2 | 1 | 256 | 512 / 512 | 31094.35 | 31094.35 | — | 6.224 | 6.22 |
| 2 | 100 | 1 | 50 / 50 | 381.65 | 1092.73 | 7.18 | 0.913 | 91.31 |
| 2 | 100 | 64 | 320 / 320 | 4107.85 | 12330.12 | 83.05 | 5.168 | 516.78 |
| 2 | 100 | 128 | 256 / 256 | 10966.01 | 23080.05 | 122.37 | 5.178 | 517.75 |
| 2 | 100 | 256 | 512 / 512 | 29304.93 | 42433.82 | 132.61 | 5.206 | 520.64 |

### H200 141GB HBM3

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 221.83 | 221.83 | — | 4.462 | 4.46 |
| 1 | 1 | 64 | 320 / 320 | 4603.63 | 4603.63 | — | 12.633 | 12.63 |
| 1 | 1 | 128 | 256 / 256 | 7731.02 | 7731.02 | — | 12.674 | 12.67 |
| 1 | 1 | 256 | 512 / 512 | 15523.32 | 15523.32 | — | 12.516 | 12.52 |
| 1 | 100 | 1 | 50 / 50 | 222.37 | 761.02 | 5.44 | 1.310 | 130.99 |
| 1 | 100 | 64 | 320 / 320 | 2075.70 | 6023.01 | 39.88 | 10.226 | 1022.45 |
| 1 | 100 | 128 | 256 / 256 | 3775.38 | 11715.59 | 80.20 | 10.819 | 1081.89 |
| 1 | 100 | 256 | 512 / 512 | 7487.71 | 23366.59 | 160.39 | 10.770 | 1076.98 |
| 2 | 1 | 1 | 50 / 50 | 396.35 | 396.35 | — | 2.508 | 2.51 |
| 2 | 1 | 64 | 320 / 320 | 9269.22 | 9269.22 | — | 6.252 | 6.25 |
| 2 | 1 | 128 | 256 / 256 | 15766.28 | 15766.28 | — | 6.161 | 6.16 |
| 2 | 1 | 256 | 512 / 512 | 31334.17 | 31334.17 | — | 6.177 | 6.18 |
| 2 | 100 | 1 | 50 / 50 | 387.14 | 932.74 | 5.51 | 1.069 | 106.93 |
| 2 | 100 | 64 | 320 / 320 | 5553.54 | 11992.99 | 65.04 | 5.318 | 531.76 |
| 2 | 100 | 128 | 256 / 256 | 6173.21 | 23062.03 | 170.59 | 5.484 | 548.41 |
| 2 | 100 | 256 | 512 / 512 | 21195.17 | 44457.15 | 234.95 | 5.440 | 544.09 |

### B200

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 175.67 | 175.67 | — | 5.639 | 5.64 |
| 1 | 1 | 64 | 320 / 320 | 2753.99 | 2753.99 | — | 21.238 | 21.24 |
| 1 | 1 | 128 | 256 / 256 | 5148.81 | 5148.81 | — | 19.810 | 19.81 |
| 1 | 1 | 256 | 512 / 512 | 10283.35 | 10283.35 | — | 19.641 | 19.64 |
| 1 | 100 | 1 | 50 / 50 | 179.78 | 601.54 | 4.26 | 1.656 | 165.64 |
| 1 | 100 | 64 | 320 / 320 | 1957.68 | 4094.71 | 21.59 | 15.325 | 1532.46 |
| 1 | 100 | 128 | 256 / 256 | 4049.01 | 6994.86 | 29.76 | 15.880 | 1587.98 |
| 1 | 100 | 256 | 512 / 512 | 8141.59 | 13294.61 | 52.05 | 16.590 | 1659.02 |
| 2 | 1 | 1 | 50 / 50 | 289.64 | 289.64 | — | 3.429 | 3.43 |
| 2 | 1 | 64 | 320 / 320 | 5372.01 | 5372.01 | — | 10.785 | 10.78 |
| 2 | 1 | 128 | 256 / 256 | 9489.39 | 9489.39 | — | 10.378 | 10.38 |
| 2 | 1 | 256 | 512 / 512 | 19633.02 | 19633.02 | — | 10.074 | 10.07 |
| 2 | 100 | 1 | 50 / 50 | 295.59 | 734.50 | 4.43 | 1.358 | 135.75 |
| 2 | 100 | 64 | 320 / 320 | 3033.43 | 6899.84 | 39.06 | 8.885 | 888.43 |
| 2 | 100 | 128 | 256 / 256 | 6155.10 | 12529.45 | 64.39 | 9.327 | 932.66 |
| 2 | 100 | 256 | 512 / 512 | 13440.46 | 25442.63 | 121.23 | 9.491 | 949.13 |

### B300

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 159.55 | 159.55 | — | 6.221 | 6.22 |
| 1 | 1 | 64 | 320 / 320 | 3078.80 | 3078.80 | — | 19.205 | 19.20 |
| 1 | 1 | 128 | 256 / 256 | 5232.55 | 5232.55 | — | 19.711 | 19.71 |
| 1 | 1 | 256 | 512 / 512 | 11479.72 | 11479.72 | — | 17.416 | 17.42 |
| 1 | 100 | 1 | 50 / 50 | 158.02 | 546.04 | 3.92 | 1.825 | 182.52 |
| 1 | 100 | 64 | 320 / 320 | 1979.67 | 3854.04 | 18.93 | 15.976 | 1597.45 |
| 1 | 100 | 128 | 256 / 256 | 4097.07 | 6712.62 | 26.42 | 15.802 | 1580.24 |
| 1 | 100 | 256 | 512 / 512 | 9021.36 | 13285.09 | 43.07 | 16.457 | 1645.61 |
| 2 | 1 | 1 | 50 / 50 | 265.94 | 265.94 | — | 3.744 | 3.74 |
| 2 | 1 | 64 | 320 / 320 | 5581.66 | 5581.66 | — | 10.500 | 10.50 |
| 2 | 1 | 128 | 256 / 256 | 9375.93 | 9375.93 | — | 10.174 | 10.17 |
| 2 | 1 | 256 | 512 / 512 | 21123.78 | 21123.78 | — | 9.293 | 9.29 |
| 2 | 100 | 1 | 50 / 50 | 292.14 | 696.09 | 4.08 | 1.432 | 143.23 |
| 2 | 100 | 64 | 320 / 320 | 3669.14 | 7079.77 | 34.45 | 8.925 | 892.37 |
| 2 | 100 | 128 | 256 / 256 | 4711.71 | 12726.17 | 80.95 | 9.748 | 974.79 |
| 2 | 100 | 256 | 512 / 512 | 18842.92 | 22515.33 | 37.10 | 8.990 | 898.94 |

### GB300

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 171.86 | 171.86 | — | 5.783 | 5.78 |
| 1 | 1 | 64 | 320 / 320 | 5738.53 | 5738.53 | — | 10.065 | 10.06 |
| 1 | 1 | 128 | 256 / 256 | 9779.66 | 9779.66 | — | 9.899 | 9.90 |
| 1 | 1 | 256 | 512 / 512 | 18754.89 | 18754.89 | — | 10.311 | 10.31 |
| 1 | 100 | 1 | 50 / 50 | 170.61 | 556.53 | 3.90 | 1.791 | 179.07 |
| 1 | 100 | 64 | 320 / 320 | 5126.22 | 5803.45 | 6.84 | 10.068 | 1006.75 |
| 1 | 100 | 128 | 256 / 256 | 9664.61 | 10339.95 | 6.82 | 9.566 | 956.55 |
| 1 | 100 | 256 | 512 / 512 | 19480.50 | 20158.87 | 6.85 | 9.692 | 969.18 |
| 2 | 1 | 1 | 50 / 50 | 304.67 | 304.67 | — | 3.267 | 3.27 |
| 2 | 1 | 64 | 320 / 320 | 11297.62 | 11297.62 | — | 5.105 | 5.11 |
| 2 | 1 | 128 | 256 / 256 | 18506.22 | 18506.22 | — | 5.216 | 5.22 |
| 2 | 1 | 256 | 512 / 512 | 36559.69 | 36559.69 | — | 5.272 | 5.27 |
| 2 | 100 | 1 | 50 / 50 | 303.19 | 699.54 | 4.00 | 1.426 | 142.60 |
| 2 | 100 | 64 | 320 / 320 | 10763.45 | 11368.53 | 6.11 | 5.095 | 509.46 |
| 2 | 100 | 128 | 256 / 256 | 18092.03 | 18695.36 | 6.09 | 5.207 | 520.67 |
| 2 | 100 | 256 | 512 / 512 | 37645.85 | 38245.59 | 6.06 | 5.060 | 505.94 |

<sub>Notes:
1. Source: vLLM inference benchmarking for `nvidia/Cosmos3-Nano`; AIPerf client was used as the benchmarking tool.
2. Hardware: results are grouped by GPU product. Latencies are averages over the measured requests.
3. **Time To First Token (TTFT)** measures latency until the first output token is emitted. **Request Latency** is end-to-end time per request. For single-token outputs (Output 1), TTFT and request latency are identical.
4. **Request Throughput** is completed requests per second. **Output Token Throughput** is generated tokens per second (for Output 1 workloads, the two throughputs match).
5. Concurrency is the number of simultaneous client requests issued by AIPerf, not tensor-parallel GPU count.</sub>

### Nano enterprise vLLM

#### DGX Spark GB10

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 946.26 | 946.26 | — | 1.055 | 1.05 |
| 1 | 1 | 64 | 42201.51 | 42201.51 | — | 1.370 | 1.37 |
| 1 | 1 | 128 | 68686.63 | 68686.63 | — | 1.407 | 1.41 |
| 1 | 1 | 256 | 137651.66 | 137651.66 | — | 1.401 | 1.40 |
| 1 | 100 | 1 | 923.39 | 7558.42 | 67.02 | 0.132 | 13.23 |
| 1 | 100 | 64 | 9246.16 | 77882.14 | 693.34 | 0.814 | 81.37 |
| 1 | 100 | 128 | 64755.74 | 159737.26 | 959.36 | 0.757 | 75.66 |
| 1 | 100 | 256 | 195251.37 | 298948.09 | 1047.46 | 0.745 | 74.47 |
| 2 | 1 | 1 | 1695.61 | 1695.61 | — | 0.589 | 0.59 |
| 2 | 1 | 64 | 101435.09 | 101435.09 | — | 0.579 | 0.58 |
| 2 | 1 | 128 | 145408.44 | 145408.44 | — | 0.670 | 0.67 |
| 2 | 1 | 256 | 293506.12 | 293506.12 | — | 0.660 | 0.66 |
| 2 | 100 | 1 | 1664.34 | 8361.85 | 67.68 | 0.120 | 11.95 |
| 2 | 100 | 64 | 60130.02 | 168318.64 | 1092.81 | 0.373 | 37.29 |
| 2 | 100 | 128 | 194276.27 | 300064.95 | 1068.57 | 0.374 | 37.36 |
| 2 | 100 | 256 | 457025.60 | 568729.10 | 1128.41 | 0.369 | 36.88 |

#### DGX Station GB300

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 165.16 | 165.16 | — | 6.013 | 6.01 |
| 1 | 1 | 64 | 5585.27 | 5585.27 | — | 10.337 | 10.34 |
| 1 | 1 | 128 | 9519.57 | 9519.57 | — | 10.164 | 10.16 |
| 1 | 1 | 256 | 18977.57 | 18977.57 | — | 10.178 | 10.18 |
| 1 | 100 | 1 | 165.92 | 571.79 | 4.10 | 1.744 | 174.38 |
| 1 | 100 | 64 | 5149.83 | 5880.21 | 7.38 | 9.955 | 995.40 |
| 1 | 100 | 128 | 9098.55 | 9841.96 | 7.51 | 10.070 | 1007.03 |
| 1 | 100 | 256 | 18614.54 | 19354.94 | 7.48 | 10.105 | 1010.53 |
| 2 | 1 | 1 | 291.76 | 291.76 | — | 3.410 | 3.41 |
| 2 | 1 | 64 | 10857.66 | 10857.66 | — | 5.320 | 5.32 |
| 2 | 1 | 128 | 18356.31 | 18356.31 | — | 5.266 | 5.27 |
| 2 | 1 | 256 | 35774.92 | 35774.92 | — | 5.389 | 5.39 |
| 2 | 100 | 1 | 290.16 | 706.44 | 4.20 | 1.412 | 141.21 |
| 2 | 100 | 64 | 10475.20 | 11113.10 | 6.44 | 5.220 | 521.95 |
| 2 | 100 | 128 | 18092.81 | 18730.00 | 6.44 | 5.207 | 520.68 |
| 2 | 100 | 256 | 35937.93 | 36577.95 | 6.46 | 5.295 | 529.52 |

#### RTX PRO 5000 72GB

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 319.53 | 319.53 | — | 3.119 | 3.12 |
| 1 | 1 | 64 | 15206.25 | 15206.25 | — | 3.819 | 3.82 |
| 1 | 1 | 128 | 25275.73 | 25275.73 | — | 3.838 | 3.84 |
| 1 | 1 | 256 | 50789.23 | 50789.23 | — | 3.807 | 3.81 |
| 1 | 100 | 1 | 332.60 | 1714.76 | 13.96 | 0.583 | 58.26 |
| 1 | 100 | 64 | 5134.45 | 20443.09 | 154.64 | 3.124 | 312.42 |
| 1 | 100 | 128 | 11042.95 | 40961.36 | 302.21 | 3.105 | 310.51 |
| 1 | 100 | 256 | 42608.57 | 78993.90 | 367.54 | 2.992 | 299.23 |
| 2 | 1 | 1 | 681.83 | 681.83 | — | 1.464 | 1.46 |
| 2 | 1 | 64 | 31179.94 | 31179.94 | — | 1.857 | 1.86 |
| 2 | 1 | 128 | 52210.33 | 52210.33 | — | 1.857 | 1.86 |
| 2 | 1 | 256 | 104025.47 | 104025.47 | — | 1.858 | 1.86 |
| 2 | 100 | 1 | 679.35 | 2092.72 | 14.28 | 0.477 | 47.75 |
| 2 | 100 | 64 | 7494.74 | 41705.74 | 345.61 | 1.531 | 153.05 |
| 2 | 100 | 128 | 42006.51 | 79119.33 | 374.88 | 1.498 | 149.77 |
| 2 | 100 | 256 | 106697.07 | 146486.35 | 401.90 | 1.489 | 148.86 |

#### RTX PRO 6000 Blackwell Workstation Edition

| FPS | Output tokens | Concurrency | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 217.95 | 217.95 | — | 4.565 | 4.56 |
| 1 | 1 | 64 | 8671.98 | 8671.98 | — | 6.689 | 6.69 |
| 1 | 1 | 128 | 14433.16 | 14433.16 | — | 6.724 | 6.72 |
| 1 | 1 | 256 | 29298.74 | 29298.74 | — | 6.579 | 6.58 |
| 1 | 100 | 1 | 222.84 | 1324.65 | 11.13 | 0.754 | 75.41 |
| 1 | 100 | 64 | 3213.75 | 12210.62 | 90.88 | 5.228 | 522.76 |
| 1 | 100 | 128 | 6234.76 | 24311.53 | 182.64 | 5.223 | 522.19 |
| 1 | 100 | 256 | 19058.03 | 51618.57 | 328.90 | 4.785 | 478.45 |
| 2 | 1 | 1 | 443.98 | 443.98 | — | 2.246 | 2.25 |
| 2 | 1 | 64 | 18184.67 | 18184.67 | — | 3.179 | 3.18 |
| 2 | 1 | 128 | 30173.30 | 30173.30 | — | 3.200 | 3.20 |
| 2 | 1 | 256 | 61416.15 | 61416.15 | — | 3.139 | 3.14 |
| 2 | 100 | 1 | 443.04 | 1570.09 | 11.38 | 0.636 | 63.62 |
| 2 | 100 | 64 | 5011.52 | 25124.12 | 203.16 | 2.538 | 253.85 |
| 2 | 100 | 128 | 18458.11 | 51551.82 | 334.30 | 2.402 | 240.22 |
| 2 | 100 | 256 | 60187.58 | 97870.03 | 380.63 | 2.328 | 232.77 |

## Cosmos3-Super Reasoner

These tables report **Cosmos3-Super** reasoner serving performance through **vLLM**. Unlike the generator sections, Reasoner benchmarks measure **text understanding and generation latency** - time to first token (TTFT) in milliseconds, end-to-end request latency in milliseconds, and token throughput under concurrent load - not diffusion sampling time. Workloads vary output sequence length and video frame rate to reflect common captioning, VQA, and video-understanding request profiles.

All runs use the **`nvidia/Cosmos3-Super`** checkpoint. Metrics are collected with the AIPerf client at client-side concurrency levels of 1, 64, 128, and 256. Each GPU section below covers four workloads (Input 50 / Output 1 or 100 / Video 1 or 2 FPS). Lower is better for latency metrics; higher is better for throughput.

GPU counts indicate tensor parallelism. Rates are totals for the listed configuration.

### RTX PRO 6000 Blackwell

**1 GPU** · Server Edition

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 606.84 | 606.84 | — | 1.643 | 1.64 |
| 1 | 1 | 64 | 320 / 320 | 26939.34 | 26939.34 | — | 2.156 | 2.16 |
| 1 | 1 | 128 | 256 / 256 | 44922.38 | 44922.38 | — | 2.163 | 2.16 |
| 1 | 1 | 256 | 512 / 512 | 89813.23 | 89813.23 | — | 2.152 | 2.15 |
| 1 | 100 | 1 | 50 / 50 | 613.00 | 5301.20 | 47.36 | 0.189 | 18.86 |
| 1 | 100 | 64 | 320 / 320 | 24721.58 | 42051.93 | 175.21 | 1.439 | 143.81 |
| 1 | 100 | 128 | 256 / 256 | 55743.48 | 72987.34 | 174.28 | 1.432 | 143.12 |
| 1 | 100 | 256 | 512 / 512 | 121642.93 | 139157.80 | 177.03 | 1.450 | 144.92 |
| 2 | 1 | 1 | 50 / 50 | 1163.64 | 1163.64 | — | 0.858 | 0.86 |
| 2 | 1 | 64 | 320 / 320 | 55313.05 | 55313.05 | — | 1.047 | 1.05 |
| 2 | 1 | 128 | 256 / 256 | 92914.73 | 92914.73 | — | 1.043 | 1.04 |
| 2 | 1 | 256 | 512 / 512 | 184742.21 | 184742.21 | — | 1.046 | 1.05 |
| 2 | 100 | 1 | 50 / 50 | 1143.39 | 5878.68 | 47.84 | 0.170 | 17.00 |
| 2 | 100 | 64 | 320 / 320 | 60436.22 | 78773.18 | 185.32 | 0.760 | 75.96 |
| 2 | 100 | 128 | 256 / 256 | 116661.35 | 134858.98 | 183.87 | 0.757 | 75.65 |
| 2 | 100 | 256 | 512 / 512 | 241873.10 | 260491.05 | 188.12 | 0.761 | 76.08 |

### H20

**8 GPUs**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 356.27 | 356.27 | — | 2.788 | 2.79 |
| 1 | 1 | 64 | 320 / 320 | 10796.36 | 10796.36 | — | 5.382 | 5.38 |
| 1 | 1 | 128 | 256 / 256 | 18216.69 | 18216.69 | — | 5.352 | 5.35 |
| 1 | 1 | 256 | 512 / 512 | 35929.03 | 35929.03 | — | 5.386 | 5.39 |
| 1 | 100 | 1 | 50 / 50 | 357.36 | 917.59 | 5.67 | 1.087 | 108.54 |
| 1 | 100 | 64 | 320 / 320 | 6811.12 | 13532.63 | 67.97 | 4.723 | 471.68 |
| 1 | 100 | 128 | 256 / 256 | 12995.10 | 26236.60 | 134.06 | 4.859 | 484.78 |
| 1 | 100 | 256 | 512 / 512 | 18619.69 | 51136.58 | 328.78 | 4.975 | 497.05 |
| 2 | 1 | 1 | 50 / 50 | 668.92 | 668.92 | — | 1.490 | 1.49 |
| 2 | 1 | 64 | 320 / 320 | 21883.24 | 21883.24 | — | 2.647 | 2.65 |
| 2 | 1 | 128 | 256 / 256 | 36714.60 | 36714.60 | — | 2.646 | 2.65 |
| 2 | 1 | 256 | 512 / 512 | 72747.05 | 72747.05 | — | 2.660 | 2.66 |
| 2 | 100 | 1 | 50 / 50 | 657.16 | 1234.32 | 5.83 | 0.808 | 80.84 |
| 2 | 100 | 64 | 320 / 320 | 13289.89 | 26420.07 | 132.65 | 2.419 | 241.80 |
| 2 | 100 | 128 | 256 / 256 | 18502.70 | 51417.76 | 332.64 | 2.475 | 247.42 |
| 2 | 100 | 256 | 512 / 512 | 46869.19 | 97272.29 | 509.28 | 2.503 | 250.26 |

### H100 NVL

**8 GPUs**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 476.77 | 476.77 | — | 2.090 | 2.09 |
| 1 | 1 | 64 | 320 / 320 | 19302.64 | 19302.64 | — | 3.009 | 3.01 |
| 1 | 1 | 128 | 256 / 256 | 32458.75 | 32458.75 | — | 2.997 | 3.00 |
| 1 | 1 | 256 | 512 / 512 | 64386.61 | 64386.61 | — | 3.003 | 3.00 |
| 1 | 100 | 1 | 50 / 50 | 479.13 | 1669.21 | 12.06 | 0.598 | 59.64 |
| 1 | 100 | 64 | 320 / 320 | 8071.65 | 24524.13 | 166.65 | 2.574 | 256.84 |
| 1 | 100 | 128 | 256 / 256 | 14819.64 | 46761.35 | 322.92 | 2.658 | 265.62 |
| 1 | 100 | 256 | 512 / 512 | 26661.04 | 89510.12 | 635.37 | 2.802 | 280.00 |
| 2 | 1 | 1 | 50 / 50 | 930.93 | 930.93 | — | 1.072 | 1.07 |
| 2 | 1 | 64 | 320 / 320 | 38384.82 | 38384.82 | — | 1.509 | 1.51 |
| 2 | 1 | 128 | 256 / 256 | 65029.38 | 65029.38 | — | 1.495 | 1.50 |
| 2 | 1 | 256 | 512 / 512 | 130093.85 | 130093.85 | — | 1.492 | 1.49 |
| 2 | 100 | 1 | 50 / 50 | 913.95 | 2110.35 | 12.11 | 0.473 | 47.26 |
| 2 | 100 | 64 | 320 / 320 | 13789.22 | 45938.88 | 324.86 | 1.370 | 137.00 |
| 2 | 100 | 128 | 256 / 256 | 27640.49 | 89622.26 | 626.21 | 1.380 | 137.92 |
| 2 | 100 | 256 | 512 / 512 | 81397.27 | 167907.02 | 874.08 | 1.426 | 142.52 |

### H200 NVL

**8 GPUs**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 347.13 | 347.13 | — | 2.864 | 2.86 |
| 1 | 1 | 64 | 320 / 320 | 9421.71 | 9421.71 | — | 6.167 | 6.17 |
| 1 | 1 | 128 | 256 / 256 | 15868.06 | 15868.06 | — | 6.149 | 6.15 |
| 1 | 1 | 256 | 512 / 512 | 31387.04 | 31387.04 | — | 6.159 | 6.16 |
| 1 | 100 | 1 | 50 / 50 | 351.74 | 1491.94 | 11.53 | 0.669 | 66.88 |
| 1 | 100 | 64 | 320 / 320 | 4129.75 | 13503.37 | 94.77 | 4.614 | 461.03 |
| 1 | 100 | 128 | 256 / 256 | 7842.33 | 24642.27 | 169.78 | 4.916 | 491.36 |
| 1 | 100 | 256 | 512 / 512 | 12389.28 | 45770.47 | 337.30 | 5.345 | 534.29 |
| 2 | 1 | 1 | 50 / 50 | 610.25 | 610.25 | — | 1.628 | 1.63 |
| 2 | 1 | 64 | 320 / 320 | 19188.25 | 19188.25 | — | 3.021 | 3.02 |
| 2 | 1 | 128 | 256 / 256 | 32531.02 | 32531.02 | — | 2.999 | 3.00 |
| 2 | 1 | 256 | 512 / 512 | 63393.20 | 63393.20 | — | 3.050 | 3.05 |
| 2 | 100 | 1 | 50 / 50 | 613.29 | 1749.61 | 11.48 | 0.571 | 57.06 |
| 2 | 100 | 64 | 320 / 320 | 7012.02 | 24385.76 | 175.58 | 2.537 | 253.53 |
| 2 | 100 | 128 | 256 / 256 | 14405.54 | 46234.02 | 322.52 | 2.576 | 257.11 |
| 2 | 100 | 256 | 512 / 512 | 39742.40 | 83004.79 | 437.17 | 2.806 | 280.45 |

### H100 80GB HBM3 (SXM)

**8 GPUs**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 232.03 | 232.03 | — | 4.270 | 4.27 |
| 1 | 1 | 64 | 320 / 320 | 3740.31 | 3740.31 | — | 15.581 | 15.58 |
| 1 | 1 | 128 | 256 / 256 | 6593.46 | 6593.46 | — | 15.079 | 15.08 |
| 1 | 1 | 256 | 512 / 512 | 13051.01 | 13051.01 | — | 15.126 | 15.13 |
| 1 | 100 | 1 | 50 / 50 | 231.99 | 800.54 | 5.75 | 1.245 | 124.32 |
| 1 | 100 | 64 | 320 / 320 | 2727.27 | 5511.98 | 28.18 | 11.575 | 1155.93 |
| 1 | 100 | 128 | 256 / 256 | 5180.77 | 10084.16 | 49.60 | 12.539 | 1251.97 |
| 1 | 100 | 256 | 512 / 512 | 9798.72 | 17577.92 | 78.76 | 13.037 | 1301.11 |
| 2 | 1 | 1 | 50 / 50 | 424.86 | 424.86 | — | 2.342 | 2.34 |
| 2 | 1 | 64 | 320 / 320 | 7458.51 | 7458.51 | — | 7.779 | 7.78 |
| 2 | 1 | 128 | 256 / 256 | 12655.64 | 12655.64 | — | 7.724 | 7.72 |
| 2 | 1 | 256 | 512 / 512 | 25224.93 | 25224.93 | — | 7.725 | 7.72 |
| 2 | 100 | 1 | 50 / 50 | 397.19 | 971.86 | 5.81 | 1.026 | 102.61 |
| 2 | 100 | 64 | 320 / 320 | 5031.73 | 9942.31 | 49.64 | 6.415 | 640.94 |
| 2 | 100 | 128 | 256 / 256 | 8790.27 | 18291.75 | 96.04 | 6.921 | 691.66 |
| 2 | 100 | 256 | 512 / 512 | 16634.80 | 33504.38 | 170.47 | 7.222 | 721.86 |

### H200 141GB HBM3

**8 GPUs**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 224.18 | 224.18 | — | 4.419 | 4.42 |
| 1 | 1 | 64 | 320 / 320 | 3662.00 | 3662.00 | — | 15.912 | 15.91 |
| 1 | 1 | 128 | 256 / 256 | 6476.88 | 6476.88 | — | 15.369 | 15.37 |
| 1 | 1 | 256 | 512 / 512 | 12798.26 | 12798.26 | — | 15.435 | 15.43 |
| 1 | 100 | 1 | 50 / 50 | 226.29 | 721.47 | 5.01 | 1.382 | 138.05 |
| 1 | 100 | 64 | 320 / 320 | 1839.49 | 5344.49 | 35.45 | 11.860 | 1184.55 |
| 1 | 100 | 128 | 256 / 256 | 5064.08 | 9702.30 | 46.92 | 12.869 | 1284.90 |
| 1 | 100 | 256 | 512 / 512 | 9468.16 | 17138.15 | 77.56 | 13.515 | 1350.02 |
| 2 | 1 | 1 | 50 / 50 | 378.48 | 378.48 | — | 2.627 | 2.63 |
| 2 | 1 | 64 | 320 / 320 | 7157.90 | 7157.90 | — | 8.098 | 8.10 |
| 2 | 1 | 128 | 256 / 256 | 12277.63 | 12277.63 | — | 7.969 | 7.97 |
| 2 | 1 | 256 | 512 / 512 | 24262.81 | 24262.81 | — | 8.017 | 8.02 |
| 2 | 100 | 1 | 50 / 50 | 420.00 | 922.26 | 5.07 | 1.081 | 108.12 |
| 2 | 100 | 64 | 320 / 320 | 4795.61 | 9348.18 | 46.02 | 6.824 | 681.89 |
| 2 | 100 | 128 | 256 / 256 | 9225.38 | 17937.76 | 88.02 | 7.068 | 706.73 |
| 2 | 100 | 256 | 512 / 512 | 15971.20 | 32034.81 | 162.29 | 7.579 | 757.76 |

### B200

**1 GPU**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 278.60 | 278.60 | — | 3.567 | 3.57 |
| 1 | 1 | 64 | 320 / 320 | 7928.08 | 7928.08 | — | 7.359 | 7.36 |
| 1 | 1 | 128 | 256 / 256 | 13727.85 | 13727.85 | — | 7.136 | 7.14 |
| 1 | 1 | 256 | 512 / 512 | 27169.37 | 27169.37 | — | 7.167 | 7.17 |
| 1 | 100 | 1 | 50 / 50 | 283.56 | 1642.08 | 13.73 | 0.608 | 60.79 |
| 1 | 100 | 64 | 320 / 320 | 5044.06 | 10844.31 | 58.63 | 5.886 | 588.15 |
| 1 | 100 | 128 | 256 / 256 | 8427.93 | 20049.78 | 117.41 | 6.331 | 632.91 |
| 1 | 100 | 256 | 512 / 512 | 19997.87 | 39211.14 | 194.15 | 6.101 | 609.88 |
| 2 | 1 | 1 | 50 / 50 | 517.56 | 517.56 | — | 1.918 | 1.92 |
| 2 | 1 | 64 | 320 / 320 | 16388.96 | 16388.96 | — | 3.544 | 3.54 |
| 2 | 1 | 128 | 256 / 256 | 27335.26 | 27335.26 | — | 3.566 | 3.57 |
| 2 | 1 | 256 | 512 / 512 | 55390.48 | 55390.48 | — | 3.502 | 3.50 |
| 2 | 100 | 1 | 50 / 50 | 507.60 | 1883.13 | 13.92 | 0.530 | 52.94 |
| 2 | 100 | 64 | 320 / 320 | 6998.69 | 20176.15 | 133.29 | 3.160 | 315.61 |
| 2 | 100 | 128 | 256 / 256 | 18597.17 | 38162.97 | 197.71 | 3.144 | 314.29 |
| 2 | 100 | 256 | 512 / 512 | 50140.78 | 71808.12 | 218.93 | 3.086 | 308.50 |

### B300

**1 GPU**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 242.24 | 242.24 | — | 4.109 | 4.11 |
| 1 | 1 | 64 | 320 / 320 | 7563.68 | 7563.68 | — | 7.719 | 7.72 |
| 1 | 1 | 128 | 256 / 256 | 12846.37 | 12846.37 | — | 7.662 | 7.66 |
| 1 | 1 | 256 | 512 / 512 | 25430.30 | 25430.30 | — | 7.667 | 7.67 |
| 1 | 100 | 1 | 50 / 50 | 257.48 | 1577.65 | 13.35 | 0.633 | 63.26 |
| 1 | 100 | 64 | 320 / 320 | 4613.59 | 10374.80 | 58.23 | 6.152 | 614.90 |
| 1 | 100 | 128 | 256 / 256 | 7516.97 | 19508.13 | 121.13 | 6.508 | 650.74 |
| 1 | 100 | 256 | 512 / 512 | 12035.29 | 37470.23 | 257.16 | 6.758 | 675.31 |
| 2 | 1 | 1 | 50 / 50 | 486.75 | 486.75 | — | 2.049 | 2.05 |
| 2 | 1 | 64 | 320 / 320 | 15793.59 | 15793.59 | — | 3.669 | 3.67 |
| 2 | 1 | 128 | 256 / 256 | 25991.47 | 25991.47 | — | 3.742 | 3.74 |
| 2 | 1 | 256 | 512 / 512 | 51702.12 | 51702.12 | — | 3.751 | 3.75 |
| 2 | 100 | 1 | 50 / 50 | 496.81 | 1833.46 | 13.51 | 0.545 | 54.47 |
| 2 | 100 | 64 | 320 / 320 | 5765.84 | 19221.03 | 135.96 | 3.317 | 331.58 |
| 2 | 100 | 128 | 256 / 256 | 10635.09 | 37247.96 | 268.98 | 3.395 | 339.34 |
| 2 | 100 | 256 | 512 / 512 | 34760.28 | 70042.47 | 356.95 | 3.437 | 343.33 |

### GB300

**1 GPU**

| FPS | Output tokens | Concurrency | Valid / total | TTFT (ms) | Latency (ms) | ITL (ms) | Req/s | Output tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 50 / 50 | 243.30 | 243.30 | — | 4.093 | 4.09 |
| 1 | 1 | 64 | 320 / 320 | 6554.72 | 6554.72 | — | 8.864 | 8.86 |
| 1 | 1 | 128 | 256 / 256 | 11114.83 | 11114.83 | — | 8.804 | 8.80 |
| 1 | 1 | 256 | 512 / 512 | 21772.10 | 21772.10 | — | 8.913 | 8.91 |
| 1 | 100 | 1 | 50 / 50 | 246.06 | 1538.81 | 13.06 | 0.649 | 64.92 |
| 1 | 100 | 64 | 320 / 320 | 2814.59 | 9096.46 | 63.48 | 7.011 | 700.78 |
| 1 | 100 | 128 | 256 / 256 | 5243.29 | 16694.83 | 115.76 | 7.599 | 759.50 |
| 1 | 100 | 256 | 512 / 512 | 8723.36 | 32025.41 | 235.58 | 7.897 | 789.16 |
| 2 | 1 | 1 | 50 / 50 | 450.26 | 450.26 | — | 2.213 | 2.21 |
| 2 | 1 | 64 | 320 / 320 | 13297.06 | 13297.06 | — | 4.355 | 4.35 |
| 2 | 1 | 128 | 256 / 256 | 22528.11 | 22528.11 | — | 4.304 | 4.30 |
| 2 | 1 | 256 | 512 / 512 | 44477.14 | 44477.14 | — | 4.346 | 4.35 |
| 2 | 100 | 1 | 50 / 50 | 468.05 | 1775.92 | 13.22 | 0.561 | 56.04 |
| 2 | 100 | 64 | 320 / 320 | 5669.30 | 17014.70 | 114.83 | 3.746 | 373.83 |
| 2 | 100 | 128 | 256 / 256 | 8803.89 | 32406.50 | 238.53 | 3.899 | 389.80 |
| 2 | 100 | 256 | 512 / 512 | 29401.21 | 60937.73 | 318.72 | 3.968 | 396.63 |

<sub>Notes:
1. Source: vLLM inference benchmarking for `nvidia/Cosmos3-Super`; AIPerf client was used as the benchmarking tool.
2. Hardware: results are grouped by GPU product. Latencies are averages over the measured requests.
3. **Time To First Token (TTFT)** measures latency until the first output token is emitted. **Request Latency** is end-to-end time per request. For single-token outputs (Output 1), TTFT and request latency are identical.
4. **Request Throughput** is completed requests per second. **Output Token Throughput** is generated tokens per second (for Output 1 workloads, the two throughputs match).
5. Concurrency is the number of simultaneous client requests issued by AIPerf, not tensor-parallel GPU count.</sub>
