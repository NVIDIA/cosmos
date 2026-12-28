# Cosmos3-Nano-FP8 Reasoner Inference Benchmarks

[Back to the inference benchmark index](../inference_benchmarks.md)

These tables measure text output through **vLLM** and, in separate sections, **NIM**, with FP8 weights. Latencies are milliseconds; request and output-token throughput are per second. Lower latency and higher throughput are better. Each system uses **one GPU or one integrated platform**; concurrency is the number of simultaneous client requests.

The datacenter workload for both engines uses 50 text input tokens and one 374×374, 30-second synthetic video: 30 frames at 1 FPS or 60 frames at 2 FPS. Requested output length is 1 or 100 tokens. KV-cache precision is separate from model-weight precision. Blank cells have no validated published measurement and must not be read as lack of support.

See [measurement settings and reproduction limits](benchmark_methodology.md). Displayed values are rounded. Trailing zeros do not imply additional measurement accuracy.

[Datacenter vLLM](#datacenter) · [Enterprise vLLM](#enterprise) · [NIM 2.2.0](#nim-serving) · [Single-token presets](#nim-ttft)

**NIM 2.2.0 vs standalone vLLM 0.34.0**

NIM delivered higher request throughput in 122 of 144 matched configurations, with a median of 1.35× vLLM's. Standalone vLLM was faster on B200 and B300 at concurrency 64 and above (median 0.89× and 0.77×). On GB300, standalone vLLM was limited by CPU video preprocessing at high concurrency.

| GPU | NIM faster | NIM / vLLM throughput (median) | Results |
|---|---:|---:|---|
| RTX PRO 6000 Blackwell Server Edition | 16/16 | 1.41× | [vLLM](#rtx-pro-6000-blackwell-server-edition) · [NIM](#rtx-pro-6000-blackwell-server-edition-default) |
| H20 | 16/16 | 1.52× | [vLLM](#h20) · [NIM](#h20-default) |
| H100 80GB HBM3 | 15/16 | 1.23× | [vLLM](#h100-80gb-hbm3) · [NIM](#h100-80gb-hbm3-default) |
| H200 141GB HBM3e | 15/16 | 1.23× | [vLLM](#h200-141gb-hbm3e) · [NIM](#h200-141gb-hbm3e-default) |
| H100 NVL | 16/16 | 1.45× | [vLLM](#h100-nvl) · [NIM](#h100-nvl-default) |
| H200 NVL | 16/16 | 1.24× | [vLLM](#h200-nvl) · [NIM](#h200-nvl-default) |
| B200 | 7/16 | 0.93× | [vLLM](#b200) · [NIM](#b200-default) |
| B300 | 5/16 | 0.79× | [vLLM](#b300) · [NIM](#b300-default) |
| GB300 | 16/16 | 3.12× | [vLLM](#gb300) · [NIM](#gb300-default) |
| **All** | **122/144** | **1.35×** | |

Each ratio compares request throughput for the same GPU, video rate, output length and concurrency.

## Datacenter

These runs use **standalone vLLM 0.34.0** and AIPerf 0.7.0 with prefix caching and the multimodal processor cache disabled.

### RTX PRO 6000 Blackwell Server Edition

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 229.73 | 5427.21 | 9117.18 | 18143.29 |
| Request Latency (ms) | 229.73 | 5427.21 | 9117.18 | 18143.29 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.321 | 10.702 | 10.694 | 10.674 |
| Output Token Throughput (Tok/s) | 4.32 | 10.70 | 10.69 | 10.67 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 398.72 | 11432.04 | 19282.45 | 38410.54 |
| Request Latency (ms) | 398.72 | 11432.04 | 19282.45 | 38410.54 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.495 | 5.060 | 5.026 | 5.031 |
| Output Token Throughput (Tok/s) | 2.50 | 5.06 | 5.03 | 5.03 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 231.20 | 2636.52 | 4071.29 | 11724.86 |
| Request Latency (ms) | 980.69 | 8400.26 | 17067.11 | 38162.02 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.017 | 7.593 | 7.423 | 6.500 |
| Output Token Throughput (Tok/s) | 101.74 | 759.26 | 742.31 | 649.97 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 414.56 | 3940.75 | 11463.83 | 42056.53 |
| Request Latency (ms) | 1190.00 | 17097.65 | 38229.90 | 72561.98 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.839 | 3.726 | 3.255 | 3.170 |
| Output Token Throughput (Tok/s) | 83.89 | 372.27 | 325.53 | 316.95 |

### H20

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 379.30 | 12294.32 | 20751.32 | 40840.42 |
| Request Latency (ms) | 379.30 | 12294.32 | 20751.32 | 40840.42 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.621 | 4.728 | 4.692 | 4.739 |
| Output Token Throughput (Tok/s) | 2.62 | 4.73 | 4.69 | 4.74 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 690.42 | 25494.33 | 42725.86 | 85093.82 |
| Request Latency (ms) | 690.42 | 25494.33 | 42725.86 | 85093.82 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.443 | 2.270 | 2.267 | 2.270 |
| Output Token Throughput (Tok/s) | 1.44 | 2.27 | 2.27 | 2.27 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 382.82 | 7561.45 | 10156.75 | 21344.60 |
| Request Latency (ms) | 821.97 | 15716.85 | 31020.60 | 62128.34 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.213 | 4.066 | 4.105 | 4.029 |
| Output Token Throughput (Tok/s) | 121.30 | 406.60 | 410.55 | 402.88 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 683.66 | 9980.62 | 21085.77 | 69543.35 |
| Request Latency (ms) | 1141.36 | 31741.35 | 63627.59 | 117600.21 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.874 | 2.012 | 1.977 | 1.975 |
| Output Token Throughput (Tok/s) | 87.43 | 201.19 | 197.65 | 197.47 |

### H100 80GB HBM3

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 211.21 | 3497.94 | 6279.58 | 12319.62 |
| Request Latency (ms) | 211.21 | 3497.94 | 6279.58 | 12319.62 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.685 | 16.642 | 15.846 | 16.013 |
| Output Token Throughput (Tok/s) | 4.69 | 16.64 | 15.85 | 16.01 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 351.04 | 7182.12 | 12417.35 | 24310.40 |
| Request Latency (ms) | 351.04 | 7182.12 | 12417.35 | 24310.40 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.830 | 8.064 | 7.882 | 7.994 |
| Output Token Throughput (Tok/s) | 2.83 | 8.06 | 7.88 | 7.99 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 214.56 | 1612.40 | 4101.96 | 9556.81 |
| Request Latency (ms) | 669.14 | 5185.12 | 9263.72 | 18854.36 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.489 | 12.074 | 12.518 | 12.864 |
| Output Token Throughput (Tok/s) | 148.93 | 1207.38 | 1251.82 | 1286.42 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 371.84 | 2561.53 | 7903.44 | 22400.51 |
| Request Latency (ms) | 839.49 | 9695.40 | 18643.47 | 33963.34 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.188 | 6.572 | 6.521 | 6.592 |
| Output Token Throughput (Tok/s) | 118.78 | 657.20 | 652.12 | 659.16 |

### H200 141GB HBM3e

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 207.85 | 3506.05 | 6276.54 | 12340.22 |
| Request Latency (ms) | 207.85 | 3506.05 | 6276.54 | 12340.22 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.765 | 16.574 | 15.861 | 16.023 |
| Output Token Throughput (Tok/s) | 4.77 | 16.57 | 15.86 | 16.02 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 349.12 | 7084.18 | 11994.74 | 24116.85 |
| Request Latency (ms) | 349.12 | 7084.18 | 11994.74 | 24116.85 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.846 | 8.177 | 8.114 | 8.062 |
| Output Token Throughput (Tok/s) | 2.85 | 8.18 | 8.11 | 8.06 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 209.64 | 1907.98 | 4376.61 | 9483.73 |
| Request Latency (ms) | 582.03 | 4812.31 | 8841.86 | 16991.88 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.712 | 12.544 | 12.999 | 13.078 |
| Output Token Throughput (Tok/s) | 171.15 | 1254.35 | 1299.90 | 1307.75 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 341.36 | 3695.41 | 6801.20 | 17520.72 |
| Request Latency (ms) | 722.99 | 9295.03 | 18120.59 | 34744.04 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.379 | 6.859 | 6.875 | 6.934 |
| Output Token Throughput (Tok/s) | 137.85 | 685.84 | 687.45 | 693.41 |

### H100 NVL

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 212.97 | 5282.39 | 8868.24 | 17723.57 |
| Request Latency (ms) | 212.97 | 5282.39 | 8868.24 | 17723.57 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.658 | 10.997 | 10.981 | 10.928 |
| Output Token Throughput (Tok/s) | 4.66 | 11.00 | 10.98 | 10.93 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 366.56 | 10848.66 | 18102.70 | 36232.75 |
| Request Latency (ms) | 366.56 | 10848.66 | 18102.70 | 36232.75 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.713 | 5.338 | 5.363 | 5.340 |
| Output Token Throughput (Tok/s) | 2.71 | 5.34 | 5.36 | 5.34 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 213.59 | 3261.93 | 4117.01 | 9730.01 |
| Request Latency (ms) | 654.83 | 7190.54 | 13946.80 | 27783.91 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.522 | 8.877 | 9.111 | 8.951 |
| Output Token Throughput (Tok/s) | 152.23 | 887.65 | 911.13 | 895.03 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 378.59 | 5199.81 | 9544.61 | 31218.02 |
| Request Latency (ms) | 829.95 | 14092.85 | 28053.22 | 52183.70 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.202 | 4.527 | 4.450 | 4.419 |
| Output Token Throughput (Tok/s) | 120.18 | 452.66 | 444.96 | 441.89 |

### H200 NVL

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 198.14 | 3744.39 | 6433.72 | 12812.44 |
| Request Latency (ms) | 198.14 | 3744.39 | 6433.72 | 12812.44 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 5.003 | 15.531 | 15.292 | 15.240 |
| Output Token Throughput (Tok/s) | 5.00 | 15.53 | 15.29 | 15.24 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 329.55 | 7686.54 | 12867.01 | 25786.99 |
| Request Latency (ms) | 329.55 | 7686.54 | 12867.01 | 25786.99 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.017 | 7.533 | 7.543 | 7.500 |
| Output Token Throughput (Tok/s) | 3.02 | 7.53 | 7.54 | 7.50 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 199.64 | 2261.46 | 3030.87 | 6838.10 |
| Request Latency (ms) | 611.81 | 5213.87 | 9979.79 | 19751.02 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.629 | 12.192 | 12.631 | 12.694 |
| Output Token Throughput (Tok/s) | 162.92 | 1219.21 | 1263.13 | 1269.38 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 330.96 | 4297.39 | 6049.27 | 18073.34 |
| Request Latency (ms) | 751.82 | 10080.95 | 19749.62 | 38026.87 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.326 | 6.324 | 6.397 | 6.348 |
| Output Token Throughput (Tok/s) | 132.64 | 632.43 | 639.70 | 634.79 |

### B200

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 164.76 | 2599.83 | 4649.01 | 9396.51 |
| Request Latency (ms) | 164.76 | 2599.83 | 4649.01 | 9396.51 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 6.006 | 22.688 | 22.259 | 22.001 |
| Output Token Throughput (Tok/s) | 6.01 | 22.69 | 22.26 | 22.00 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 271.07 | 5144.84 | 8502.59 | 18226.82 |
| Request Latency (ms) | 271.07 | 5144.84 | 8502.59 | 18226.82 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.662 | 11.383 | 11.925 | 10.964 |
| Output Token Throughput (Tok/s) | 3.66 | 11.38 | 11.92 | 10.96 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 168.46 | 2099.20 | 5029.45 | 10413.77 |
| Request Latency (ms) | 479.21 | 3522.80 | 6420.11 | 12286.67 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.078 | 17.927 | 18.052 | 18.285 |
| Output Token Throughput (Tok/s) | 207.78 | 1792.35 | 1805.12 | 1828.40 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 283.10 | 3410.01 | 6632.32 | 16838.48 |
| Request Latency (ms) | 605.50 | 5785.69 | 10610.10 | 20823.87 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.646 | 10.749 | 10.915 | 10.903 |
| Output Token Throughput (Tok/s) | 164.59 | 1074.84 | 1091.48 | 1090.24 |

### B300

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 149.69 | 3288.59 | 5679.16 | 8869.32 |
| Request Latency (ms) | 149.69 | 3288.59 | 5679.16 | 8869.32 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 6.634 | 17.765 | 17.474 | 23.684 |
| Output Token Throughput (Tok/s) | 6.63 | 17.77 | 17.47 | 23.68 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 267.47 | 6086.48 | 10839.77 | 21808.90 |
| Request Latency (ms) | 267.47 | 6086.48 | 10839.77 | 21808.90 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.721 | 9.798 | 8.996 | 9.016 |
| Output Token Throughput (Tok/s) | 3.72 | 9.80 | 9.00 | 9.02 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 138.96 | 2294.85 | 6239.19 | 11516.70 |
| Request Latency (ms) | 428.24 | 3417.02 | 6897.88 | 12483.12 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.325 | 17.135 | 14.861 | 16.420 |
| Output Token Throughput (Tok/s) | 232.52 | 1713.43 | 1485.86 | 1641.89 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 276.55 | 5499.98 | 8138.97 | 24434.02 |
| Request Latency (ms) | 580.34 | 6512.64 | 9821.45 | 25075.64 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.717 | 9.288 | 9.619 | 7.904 |
| Output Token Throughput (Tok/s) | 171.71 | 928.83 | 961.86 | 790.35 |

### GB300

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 163.08 | 5774.20 | 9707.83 | 19354.25 |
| Request Latency (ms) | 163.08 | 5774.20 | 9707.83 | 19354.25 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 6.093 | 9.998 | 9.995 | 10.011 |
| Output Token Throughput (Tok/s) | 6.09 | 10.00 | 10.00 | 10.01 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 288.92 | 11058.29 | 18575.94 | 36809.12 |
| Request Latency (ms) | 288.92 | 11058.29 | 18575.94 | 36809.12 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.446 | 5.220 | 5.194 | 5.241 |
| Output Token Throughput (Tok/s) | 3.45 | 5.22 | 5.19 | 5.24 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 163.36 | 5479.19 | 9712.16 | 19785.99 |
| Request Latency (ms) | 452.87 | 5897.44 | 10133.23 | 20216.46 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.201 | 9.867 | 9.731 | 9.668 |
| Output Token Throughput (Tok/s) | 220.12 | 986.74 | 973.13 | 966.69 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 294.59 | 10822.87 | 18851.96 | 36578.85 |
| Request Latency (ms) | 585.16 | 11222.39 | 19247.06 | 36972.14 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.702 | 5.153 | 5.044 | 5.226 |
| Output Token Throughput (Tok/s) | 170.24 | 515.30 | 504.40 | 522.53 |

## Enterprise

These runs use **standalone vLLM 0.34.0**. Request counts were unavailable.

### DGX Spark GB10

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 617.85 | 27432.04 | 45607.92 | 92700.04 |
| Request Latency (ms) | 617.85 | 27432.04 | 45607.92 | 92700.04 |
| Request Throughput (Req/s) | 1.614 | 2.109 | 2.123 | 2.088 |
| Output Token Throughput (Tok/s) | 1.61 | 2.11 | 2.12 | 2.09 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1206.95 | 56739.96 | 99308.37 | 199214.29 |
| Request Latency (ms) | 1206.95 | 56739.96 | 99308.37 | 199214.29 |
| Request Throughput (Req/s) | 0.827 | 1.020 | 0.985 | 0.981 |
| Output Token Throughput (Tok/s) | 0.83 | 1.02 | 0.99 | 0.98 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 636.78 | 7140.83 | 48681.09 | 151769.27 |
| Request Latency (ms) | 4499.86 | 60101.09 | 122270.24 | 233098.76 |
| Request Throughput (Req/s) | 0.222 | 1.056 | 0.989 | 0.954 |
| Output Token Throughput (Tok/s) | 22.21 | 105.57 | 98.94 | 95.43 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1200.48 | 46076.87 | 149665.97 | 358568.65 |
| Request Latency (ms) | 5183.16 | 129917.44 | 231793.46 | 446234.51 |
| Request Throughput (Req/s) | 0.193 | 0.483 | 0.483 | 0.470 |
| Output Token Throughput (Tok/s) | 19.28 | 48.31 | 48.31 | 47.00 |

### DGX Station GB300

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 155.85 | 5541.82 | 9446.65 | 18659.01 |
| Request Latency (ms) | 155.85 | 5541.82 | 9446.65 | 18659.01 |
| Request Throughput (Req/s) | 6.369 | 10.417 | 10.239 | 10.351 |
| Output Token Throughput (Tok/s) | 6.37 | 10.42 | 10.24 | 10.35 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 277.21 | 10984.98 | 18172.00 | 35983.47 |
| Request Latency (ms) | 277.21 | 10984.98 | 18172.00 | 35983.47 |
| Request Throughput (Req/s) | 3.589 | 5.256 | 5.306 | 5.366 |
| Output Token Throughput (Tok/s) | 3.59 | 5.26 | 5.31 | 5.37 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 157.03 | 5405.60 | 9515.00 | 18743.49 |
| Request Latency (ms) | 448.09 | 5835.73 | 9943.85 | 19170.90 |
| Request Throughput (Req/s) | 2.224 | 9.977 | 9.858 | 10.169 |
| Output Token Throughput (Tok/s) | 222.40 | 997.61 | 985.80 | 1016.77 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 276.71 | 10482.57 | 18045.59 | 35791.83 |
| Request Latency (ms) | 577.51 | 10893.83 | 18459.37 | 36204.61 |
| Request Throughput (Req/s) | 1.726 | 5.313 | 5.261 | 5.334 |
| Output Token Throughput (Tok/s) | 172.63 | 531.23 | 526.14 | 533.34 |

### RTX PRO 5000 72GB

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 232.08 | 9820.97 | 16344.05 | 33089.44 |
| Request Latency (ms) | 232.08 | 9820.97 | 16344.05 | 33089.44 |
| Request Throughput (Req/s) | 4.290 | 5.911 | 5.936 | 5.833 |
| Output Token Throughput (Tok/s) | 4.29 | 5.91 | 5.94 | 5.83 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 501.09 | 20819.73 | 34695.44 | 69633.80 |
| Request Latency (ms) | 501.09 | 20819.73 | 34695.44 | 69633.80 |
| Request Throughput (Req/s) | 1.991 | 2.780 | 2.788 | 2.774 |
| Output Token Throughput (Tok/s) | 1.99 | 2.78 | 2.79 | 2.77 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 234.99 | 3754.37 | 7437.34 | 27612.47 |
| Request Latency (ms) | 1127.34 | 13980.24 | 28569.64 | 57214.41 |
| Request Throughput (Req/s) | 0.886 | 4.568 | 4.448 | 4.171 |
| Output Token Throughput (Tok/s) | 88.57 | 456.71 | 444.80 | 417.11 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 509.82 | 5514.01 | 27350.75 | 74587.12 |
| Request Latency (ms) | 1436.59 | 29749.48 | 58109.45 | 107866.83 |
| Request Throughput (Req/s) | 0.695 | 2.145 | 2.065 | 2.048 |
| Output Token Throughput (Tok/s) | 69.53 | 214.51 | 206.55 | 204.83 |

### RTX PRO 6000 Blackwell Workstation Edition

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 176.42 | 5885.31 | 9778.95 | 19782.42 |
| Request Latency (ms) | 176.42 | 5885.31 | 9778.95 | 19782.42 |
| Request Throughput (Req/s) | 5.636 | 9.862 | 9.940 | 9.753 |
| Output Token Throughput (Tok/s) | 5.64 | 9.86 | 9.94 | 9.75 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 350.67 | 12578.23 | 20870.15 | 42570.07 |
| Request Latency (ms) | 350.67 | 12578.23 | 20870.15 | 42570.07 |
| Request Throughput (Req/s) | 2.842 | 4.595 | 4.633 | 4.531 |
| Output Token Throughput (Tok/s) | 2.84 | 4.60 | 4.63 | 4.53 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 179.17 | 2463.82 | 4468.23 | 12404.92 |
| Request Latency (ms) | 865.59 | 8785.75 | 17904.61 | 39499.28 |
| Request Throughput (Req/s) | 1.153 | 7.264 | 7.083 | 6.288 |
| Output Token Throughput (Tok/s) | 115.30 | 726.37 | 708.21 | 628.71 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 372.85 | 3585.23 | 12078.00 | 44522.54 |
| Request Latency (ms) | 1087.89 | 18559.32 | 39933.00 | 76611.31 |
| Request Throughput (Req/s) | 0.918 | 3.435 | 3.123 | 3.008 |
| Output Token Throughput (Tok/s) | 91.75 | 343.49 | 312.32 | 300.75 |

## NIM serving

NIM 2.2.0 uses the default preset on one GPU with prefix reuse and the multimodal preprocessor cache disabled. Request Count gives the recorded requests. See the [single-token preset comparison](#nim-ttft) for the alternative latency settings.

### NIM default

#### RTX PRO 6000 Blackwell Server Edition (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 137.31 | 4305.14 | 7514.50 | 17078.89 |
| Request Latency (ms) | 137.31 | 4305.14 | 7514.50 | 17078.89 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.086 | 13.858 | 13.648 | 12.244 |
| Output Token Throughput (Tok/s) | 7.09 | 13.86 | 13.65 | 12.24 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 302.63 | 8411.82 | 14403.21 | 28673.98 |
| Request Latency (ms) | 302.63 | 8411.82 | 14403.21 | 28673.98 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.256 | 7.000 | 6.974 | 6.972 |
| Output Token Throughput (Tok/s) | 3.26 | 7.00 | 6.97 | 6.97 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 132.70 | 1531.93 | 3780.79 | 7202.55 |
| Request Latency (ms) | 529.66 | 6033.29 | 11612.33 | 25562.10 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.880 | 10.375 | 10.629 | 9.764 |
| Output Token Throughput (Tok/s) | 187.94 | 1037.47 | 1062.91 | 976.37 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 296.29 | 2541.03 | 6451.82 | 18323.49 |
| Request Latency (ms) | 754.82 | 10811.79 | 21172.29 | 41969.84 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.321 | 5.845 | 5.898 | 5.818 |
| Output Token Throughput (Tok/s) | 132.13 | 584.46 | 589.78 | 581.75 |

#### H20 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 231.48 | 8888.39 | 15131.33 | 30360.50 |
| Request Latency (ms) | 231.48 | 8888.39 | 15131.33 | 30360.50 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.274 | 6.700 | 6.770 | 6.670 |
| Output Token Throughput (Tok/s) | 4.27 | 6.70 | 6.77 | 6.67 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 471.47 | 17021.17 | 29087.73 | 57724.22 |
| Request Latency (ms) | 471.47 | 17021.17 | 29087.73 | 57724.22 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.098 | 3.456 | 3.444 | 3.446 |
| Output Token Throughput (Tok/s) | 2.10 | 3.46 | 3.44 | 3.45 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 238.31 | 2568.98 | 6972.42 | 13142.03 |
| Request Latency (ms) | 491.68 | 11753.21 | 23171.40 | 45700.40 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.024 | 5.385 | 5.391 | 5.469 |
| Output Token Throughput (Tok/s) | 202.38 | 538.51 | 539.04 | 546.80 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 468.77 | 4810.98 | 12580.29 | 36591.39 |
| Request Latency (ms) | 703.44 | 20876.44 | 41429.80 | 80985.04 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.416 | 3.043 | 3.047 | 3.034 |
| Output Token Throughput (Tok/s) | 141.54 | 304.25 | 304.72 | 303.39 |

#### H100 80GB HBM3 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 134.66 | 3219.57 | 5368.16 | 11185.62 |
| Request Latency (ms) | 134.66 | 3219.57 | 5368.16 | 11185.62 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.181 | 17.988 | 19.718 | 17.770 |
| Output Token Throughput (Tok/s) | 7.18 | 17.99 | 19.72 | 17.77 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 253.31 | 7176.93 | 11591.22 | 24324.23 |
| Request Latency (ms) | 253.31 | 7176.93 | 11591.22 | 24324.23 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.878 | 8.049 | 8.334 | 8.001 |
| Output Token Throughput (Tok/s) | 3.88 | 8.05 | 8.33 | 8.00 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 138.88 | 1752.48 | 4102.17 | 6002.82 |
| Request Latency (ms) | 398.12 | 3951.11 | 7824.39 | 15908.23 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.497 | 15.508 | 15.956 | 15.705 |
| Output Token Throughput (Tok/s) | 249.59 | 1550.78 | 1595.46 | 1570.47 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 273.65 | 4766.77 | 10819.15 | 21262.68 |
| Request Latency (ms) | 552.32 | 7059.59 | 12590.32 | 24619.31 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.802 | 8.437 | 7.874 | 7.982 |
| Output Token Throughput (Tok/s) | 180.20 | 843.70 | 787.42 | 798.18 |

#### H200 141GB HBM3e (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 129.84 | 3460.24 | 5556.72 | 11031.51 |
| Request Latency (ms) | 129.84 | 3460.24 | 5556.72 | 11031.51 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.557 | 16.756 | 17.708 | 17.797 |
| Output Token Throughput (Tok/s) | 7.56 | 16.76 | 17.71 | 17.80 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 258.24 | 7088.68 | 11722.80 | 22651.73 |
| Request Latency (ms) | 258.24 | 7088.68 | 11722.80 | 22651.73 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.802 | 8.143 | 8.323 | 8.591 |
| Output Token Throughput (Tok/s) | 3.80 | 8.14 | 8.32 | 8.59 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 131.85 | 1846.16 | 4296.77 | 5800.15 |
| Request Latency (ms) | 335.00 | 4055.01 | 7646.09 | 15513.07 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.964 | 15.343 | 16.066 | 16.125 |
| Output Token Throughput (Tok/s) | 296.32 | 1534.22 | 1606.58 | 1612.36 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 257.48 | 4652.40 | 9244.58 | 19092.02 |
| Request Latency (ms) | 492.32 | 6976.74 | 11771.79 | 23278.08 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.021 | 8.812 | 8.582 | 8.472 |
| Output Token Throughput (Tok/s) | 202.11 | 881.21 | 858.24 | 847.21 |

#### H100 NVL (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 120.26 | 4040.39 | 7057.08 | 14178.42 |
| Request Latency (ms) | 120.26 | 4040.39 | 7057.08 | 14178.42 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 8.162 | 14.848 | 14.846 | 14.625 |
| Output Token Throughput (Tok/s) | 8.16 | 14.85 | 14.85 | 14.63 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 268.43 | 7621.30 | 13059.89 | 26194.03 |
| Request Latency (ms) | 268.43 | 7621.30 | 13059.89 | 26194.03 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.668 | 7.756 | 7.801 | 7.727 |
| Output Token Throughput (Tok/s) | 3.67 | 7.76 | 7.80 | 7.73 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 125.46 | 1763.11 | 3691.83 | 6652.47 |
| Request Latency (ms) | 370.65 | 5284.74 | 10319.99 | 20753.00 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.683 | 11.918 | 12.070 | 12.048 |
| Output Token Throughput (Tok/s) | 268.27 | 1191.61 | 1207.00 | 1204.81 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 270.51 | 3804.48 | 6243.18 | 16064.60 |
| Request Latency (ms) | 528.13 | 9308.84 | 18269.94 | 36029.74 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.886 | 6.781 | 6.870 | 6.824 |
| Output Token Throughput (Tok/s) | 188.64 | 678.06 | 687.02 | 682.35 |

#### H200 NVL (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 108.33 | 3250.91 | 5800.68 | 11469.96 |
| Request Latency (ms) | 108.33 | 3250.91 | 5800.68 | 11469.96 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 9.057 | 18.634 | 18.298 | 18.224 |
| Output Token Throughput (Tok/s) | 9.06 | 18.63 | 18.30 | 18.22 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 246.90 | 6030.05 | 10739.29 | 23036.71 |
| Request Latency (ms) | 246.90 | 6030.05 | 10739.29 | 23036.71 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.983 | 9.607 | 9.014 | 8.410 |
| Output Token Throughput (Tok/s) | 3.98 | 9.61 | 9.01 | 8.41 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 120.78 | 1500.41 | 3332.66 | 5729.10 |
| Request Latency (ms) | 337.54 | 4201.72 | 8125.81 | 16645.48 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.943 | 14.601 | 15.279 | 14.990 |
| Output Token Throughput (Tok/s) | 294.26 | 1460.16 | 1527.85 | 1498.79 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 246.08 | 2798.95 | 4796.64 | 12704.92 |
| Request Latency (ms) | 497.32 | 7429.08 | 14418.62 | 28646.16 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.001 | 8.524 | 8.601 | 8.603 |
| Output Token Throughput (Tok/s) | 200.11 | 852.41 | 860.11 | 860.21 |

#### B200 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 96.70 | 2909.24 | 4983.47 | 9729.87 |
| Request Latency (ms) | 96.70 | 2909.24 | 4983.47 | 9729.87 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 10.099 | 19.918 | 19.834 | 20.243 |
| Output Token Throughput (Tok/s) | 10.10 | 19.92 | 19.83 | 20.24 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 224.84 | 5722.46 | 10868.54 | 18995.07 |
| Request Latency (ms) | 224.84 | 5722.46 | 10868.54 | 18995.07 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.359 | 10.049 | 8.937 | 10.208 |
| Output Token Throughput (Tok/s) | 4.36 | 10.05 | 8.94 | 10.21 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 100.03 | 1679.23 | 4485.33 | 7651.55 |
| Request Latency (ms) | 281.91 | 2728.34 | 5178.00 | 9295.96 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.518 | 22.234 | 19.556 | 23.487 |
| Output Token Throughput (Tok/s) | 351.76 | 2223.17 | 1955.45 | 2348.67 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 209.58 | 5594.57 | 10162.63 | 22394.69 |
| Request Latency (ms) | 389.95 | 6035.38 | 10636.33 | 22802.17 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.548 | 9.602 | 9.126 | 8.584 |
| Output Token Throughput (Tok/s) | 254.84 | 960.16 | 912.55 | 858.37 |

#### B300 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 124.44 | 4185.61 | 7264.57 | 15031.19 |
| Request Latency (ms) | 124.44 | 4185.61 | 7264.57 | 15031.19 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.938 | 14.166 | 13.424 | 12.936 |
| Output Token Throughput (Tok/s) | 7.94 | 14.17 | 13.42 | 12.94 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 228.60 | 9825.05 | 16512.47 | 37954.07 |
| Request Latency (ms) | 228.60 | 9825.05 | 16512.47 | 37954.07 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.282 | 5.886 | 5.883 | 5.142 |
| Output Token Throughput (Tok/s) | 4.28 | 5.89 | 5.88 | 5.14 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 126.00 | 4035.83 | 7963.68 | 5703.00 |
| Request Latency (ms) | 290.50 | 4409.81 | 8325.22 | 9148.71 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.422 | 13.242 | 11.943 | 24.323 |
| Output Token Throughput (Tok/s) | 342.22 | 1324.17 | 1194.28 | 2432.29 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 279.40 | 7778.07 | 16675.41 | 30037.86 |
| Request Latency (ms) | 454.57 | 8088.38 | 16949.73 | 30334.93 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.189 | 7.088 | 5.753 | 6.386 |
| Output Token Throughput (Tok/s) | 218.88 | 708.85 | 575.39 | 638.62 |

#### GB300 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 113.09 | 1842.54 | 2957.76 | 5943.79 |
| Request Latency (ms) | 113.09 | 1842.54 | 2957.76 | 5943.79 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 8.722 | 32.514 | 34.737 | 35.391 |
| Output Token Throughput (Tok/s) | 8.72 | 32.51 | 34.74 | 35.39 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 133.11 | 2965.81 | 5782.17 | 10196.78 |
| Request Latency (ms) | 133.11 | 2965.81 | 5782.17 | 10196.78 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.354 | 19.896 | 17.280 | 20.023 |
| Output Token Throughput (Tok/s) | 7.35 | 19.90 | 17.28 | 20.02 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 105.33 | 1009.16 | 1801.47 | 4680.41 |
| Request Latency (ms) | 264.23 | 2339.10 | 4004.94 | 9006.10 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.763 | 26.647 | 28.689 | 27.247 |
| Output Token Throughput (Tok/s) | 376.20 | 2664.41 | 2868.13 | 2724.74 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 126.43 | 2391.29 | 3803.96 | 6330.44 |
| Request Latency (ms) | 305.00 | 4113.52 | 7472.64 | 14085.28 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.262 | 15.432 | 16.511 | 17.427 |
| Output Token Throughput (Tok/s) | 326.23 | 1542.97 | 1651.06 | 1742.68 |

### NIM TTFT

For one output token, time to first token equals end-to-end request latency. Each cell shows **default / TTFT preset** in milliseconds at the indicated concurrency. Lower is better. The main results above use the default preset throughout. OOM indicates that the TTFT preset ran out of memory.

| GPU | FPS | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Server Edition | 1 | 137.31 / 136.88 | 4305.14 / 4033.35 | 7514.50 / OOM | 17078.89 / OOM |
| RTX PRO 6000 Blackwell Server Edition | 2 | 302.63 / 315.11 | 8411.82 / OOM | 14403.21 / OOM | 28673.98 / OOM |
| H20 | 1 | 231.48 / 248.90 | 8888.39 / 8223.05 | 15131.33 / 14132.55 | 30360.50 / 27610.24 |
| H20 | 2 | 471.47 / 492.30 | 17021.17 / 15758.20 | 29087.73 / 26919.71 | 57724.22 / 52871.93 |
| H100 80GB HBM3 | 1 | 134.66 / 143.99 | 3219.57 / 3283.23 | 5368.16 / 5588.81 | 11185.62 / 10726.40 |
| H100 80GB HBM3 | 2 | 253.31 / 290.99 | 7176.93 / 7416.26 | 11591.22 / 11445.49 | 24324.23 / 23372.28 |
| H200 141GB HBM3e | 1 | 129.84 / 140.52 | 3460.24 / 3245.16 | 5556.72 / 5442.70 | 11031.51 / 11071.68 |
| H200 141GB HBM3e | 2 | 258.24 / 283.93 | 7088.68 / 6960.56 | 11722.80 / 12309.20 | 22651.73 / 23152.09 |
| H100 NVL | 1 | 120.26 / 138.64 | 4040.39 / 3464.73 | 7057.08 / 6338.78 | 14178.42 / 11740.20 |
| H100 NVL | 2 | 268.43 / 294.23 | 7621.30 / 6633.26 | 13059.89 / 11339.94 | 26194.03 / 22432.85 |
| H200 NVL | 1 | 108.33 / 130.18 | 3250.91 / 2932.48 | 5800.68 / 4652.28 | 11469.96 / 9485.66 |
| H200 NVL | 2 | 246.90 / 269.65 | 6030.05 / 5785.62 | 10739.29 / 11195.93 | 23036.71 / 21169.03 |
| B200 | 1 | 96.70 / 102.96 | 2909.24 / 2765.26 | 4983.47 / 5001.04 | 9729.87 / 9591.77 |
| B200 | 2 | 224.84 / 233.44 | 5722.46 / 6023.91 | 10868.54 / 9140.55 | 18995.07 / 22121.07 |
| B300 | 1 | 124.44 / 125.66 | 4185.61 / 4156.07 | 7264.57 / 7218.90 | 15031.19 / 15592.54 |
| B300 | 2 | 228.60 / 309.15 | 9825.05 / 10001.26 | 16512.47 / 17088.59 | 37954.07 / 29799.87 |
| GB300 | 1 | 113.09 / 86.47 | 1842.54 / 1682.41 | 2957.76 / 2561.57 | 5943.79 / 5553.01 |
| GB300 | 2 | 133.11 / 141.79 | 2965.81 / 2999.67 | 5782.17 / 4656.71 | 10196.78 / 9434.20 |
