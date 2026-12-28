# Cosmos3-Edge-FP8 Reasoner Inference Benchmarks

[Back to the inference benchmark index](../inference_benchmarks.md)

These tables measure text output through **vLLM** and, in separate sections, **NIM**, with FP8 weights. Latencies are milliseconds; request and output-token throughput are per second. Lower latency and higher throughput are better. Each system uses **one GPU or one integrated platform**; concurrency is the number of simultaneous client requests.

The datacenter workload for both engines uses 50 text input tokens and one 374×374, 30-second synthetic video: 30 frames at 1 FPS or 60 frames at 2 FPS. Requested output length is 1 or 100 tokens. KV-cache precision is separate from model-weight precision. Blank cells have no validated published measurement and must not be read as lack of support.

See [measurement settings and reproduction limits](benchmark_methodology.md). Displayed values are rounded. Trailing zeros do not imply additional measurement accuracy.

**Request accounting:** Request Count gives the number of usable replies. Where it is below the measured requests, metrics cover successful requests only.

[Datacenter vLLM](#datacenter) · [Enterprise vLLM](#enterprise) · [Embedded vLLM](#embedded) · [NIM 2.2.0](#nim-serving) · [Embedded NIM](#nim-embedded)

**NIM 2.2.0 vs standalone vLLM 0.34.0**

NIM delivered higher request throughput in all 48 matched configurations, with a median of 1.92× vLLM's.

| GPU | NIM faster | NIM / vLLM throughput (median) | Results |
|---|---:|---:|---|
| RTX PRO 6000 Blackwell Server Edition | 8/8 | 1.57× | [vLLM](#rtx-pro-6000-blackwell-server-edition) · [NIM](#rtx-pro-6000-blackwell-server-edition-default) |
| H20 | 8/8 | 1.47× | [vLLM](#h20) · [NIM](#h20-default) |
| H100 80GB HBM3 | 8/8 | 2.17× | [vLLM](#h100-80gb-hbm3) · [NIM](#h100-80gb-hbm3-default) |
| H200 141GB HBM3e | 8/8 | 2.27× | [vLLM](#h200-141gb-hbm3e) · [NIM](#h200-141gb-hbm3e-default) |
| H100 NVL | 8/8 | 1.67× | [vLLM](#h100-nvl) · [NIM](#h100-nvl-default) |
| H200 NVL | 8/8 | 2.09× | [vLLM](#h200-nvl) · [NIM](#h200-nvl-default) |
| **All** | **48/48** | **1.92×** | |

Each ratio compares request throughput for the same GPU, video rate, output length and concurrency. Only 100-token outputs are compared because some one-token requests returned empty replies.

## Datacenter

These runs use **standalone vLLM 0.34.0** and AIPerf 0.7.0 with prefix caching and the multimodal processor cache disabled.

At 2 FPS, one output token and concurrency 256 on H20 and RTX PRO 6000 Server Edition, the averages cover 511 valid replies out of 512 requests.

### RTX PRO 6000 Blackwell Server Edition

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 319.72 | 5939.61 | 11324.25 | 22381.69 |
| Request Latency (ms) | 319.72 | 5939.61 | 11324.25 | 22381.69 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.109 | 9.776 | 8.762 | 8.852 |
| Output Token Throughput (Tok/s) | 3.11 | 9.78 | 8.76 | 8.85 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 640.07 | 15012.32 | 26175.03 | 51073.64 |
| Request Latency (ms) | 640.07 | 15012.32 | 26175.03 | 51073.64 |
| Request Count (requests) | 50 | 320 | 256 | 511 |
| Request Throughput (Req/s) | 1.553 | 3.859 | 3.715 | 3.806 |
| Output Token Throughput (Tok/s) | 1.55 | 3.86 | 3.71 | 3.81 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 319.07 | 1622.89 | 4587.40 | 17294.53 |
| Request Latency (ms) | 601.21 | 8592.92 | 18133.22 | 36177.26 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.658 | 7.360 | 6.902 | 6.599 |
| Output Token Throughput (Tok/s) | 165.64 | 735.63 | 689.59 | 659.34 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 654.65 | 3832.85 | 18583.95 | 46949.21 |
| Request Latency (ms) | 967.10 | 18532.15 | 35772.71 | 67119.46 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.030 | 3.411 | 3.346 | 3.288 |
| Output Token Throughput (Tok/s) | 102.95 | 340.47 | 334.08 | 328.36 |

### H20

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 475.86 | 11930.85 | 20262.69 | 39792.76 |
| Request Latency (ms) | 475.86 | 11930.85 | 20262.69 | 39792.76 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.085 | 4.857 | 4.798 | 4.860 |
| Output Token Throughput (Tok/s) | 2.09 | 4.86 | 4.80 | 4.86 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 939.51 | 25651.65 | 43075.35 | 86143.91 |
| Request Latency (ms) | 939.51 | 25651.65 | 43075.35 | 86143.91 |
| Request Count (requests) | 50 | 320 | 256 | 511 |
| Request Throughput (Req/s) | 1.059 | 2.256 | 2.249 | 2.235 |
| Output Token Throughput (Tok/s) | 1.06 | 2.26 | 2.25 | 2.23 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 485.20 | 5254.73 | 8468.25 | 29483.29 |
| Request Latency (ms) | 697.01 | 15676.04 | 31644.99 | 61201.50 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.425 | 4.072 | 4.006 | 3.953 |
| Output Token Throughput (Tok/s) | 142.43 | 406.77 | 400.13 | 394.87 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 953.98 | 8894.89 | 30494.38 | 82486.01 |
| Request Latency (ms) | 1194.40 | 33562.59 | 64994.92 | 120252.35 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.834 | 1.900 | 1.865 | 1.851 |
| Output Token Throughput (Tok/s) | 83.31 | 189.66 | 186.16 | 184.80 |

### H100 80GB HBM3

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 291.76 | 8834.47 | 13457.24 | 27328.91 |
| Request Latency (ms) | 291.76 | 8834.47 | 13457.24 | 27328.91 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.402 | 6.576 | 7.270 | 7.153 |
| Output Token Throughput (Tok/s) | 3.40 | 6.58 | 7.27 | 7.15 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 601.13 | 16958.73 | 31617.91 | 59642.70 |
| Request Latency (ms) | 601.13 | 16958.73 | 31617.91 | 59642.70 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.650 | 3.415 | 3.053 | 3.251 |
| Output Token Throughput (Tok/s) | 1.65 | 3.42 | 3.05 | 3.25 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 298.27 | 7948.95 | 13669.48 | 28651.40 |
| Request Latency (ms) | 505.56 | 8347.37 | 14081.63 | 29048.40 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.969 | 6.988 | 7.021 | 6.824 |
| Output Token Throughput (Tok/s) | 196.80 | 698.18 | 701.47 | 681.68 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 611.57 | 18845.82 | 29993.20 | 62753.06 |
| Request Latency (ms) | 834.67 | 19204.81 | 30366.26 | 63115.04 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.191 | 3.010 | 3.214 | 3.084 |
| Output Token Throughput (Tok/s) | 118.90 | 300.31 | 320.72 | 307.81 |

### H200 141GB HBM3e

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 299.66 | 7313.80 | 13544.84 | 28910.83 |
| Request Latency (ms) | 299.66 | 7313.80 | 13544.84 | 28910.83 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.314 | 7.968 | 7.258 | 6.756 |
| Output Token Throughput (Tok/s) | 3.31 | 7.97 | 7.26 | 6.76 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 584.89 | 17708.13 | 30311.20 | 59706.32 |
| Request Latency (ms) | 584.89 | 17708.13 | 30311.20 | 59706.32 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.696 | 3.268 | 3.215 | 3.242 |
| Output Token Throughput (Tok/s) | 1.70 | 3.27 | 3.22 | 3.24 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 293.98 | 7889.12 | 13857.93 | 27401.62 |
| Request Latency (ms) | 479.75 | 8213.91 | 14175.30 | 27733.63 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.074 | 7.096 | 6.987 | 7.111 |
| Output Token Throughput (Tok/s) | 207.09 | 708.87 | 697.97 | 710.36 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 607.99 | 17753.00 | 30969.98 | 62516.40 |
| Request Latency (ms) | 805.63 | 18077.88 | 31283.22 | 62815.54 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.233 | 3.210 | 3.117 | 3.094 |
| Output Token Throughput (Tok/s) | 123.02 | 320.58 | 311.10 | 308.89 |

### H100 NVL

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 290.19 | 6513.12 | 11127.76 | 22021.74 |
| Request Latency (ms) | 290.19 | 6513.12 | 11127.76 | 22021.74 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.422 | 8.956 | 8.861 | 9.011 |
| Output Token Throughput (Tok/s) | 3.42 | 8.96 | 8.86 | 9.01 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 587.66 | 15246.96 | 25725.64 | 51277.96 |
| Request Latency (ms) | 587.66 | 15246.96 | 25725.64 | 51277.96 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.691 | 3.807 | 3.793 | 3.812 |
| Output Token Throughput (Tok/s) | 1.69 | 3.81 | 3.79 | 3.81 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 277.38 | 3280.25 | 9036.88 | 21843.48 |
| Request Latency (ms) | 493.46 | 6585.84 | 12709.91 | 25838.37 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.017 | 9.293 | 8.942 | 8.658 |
| Output Token Throughput (Tok/s) | 201.70 | 928.58 | 893.13 | 864.94 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 597.90 | 14723.44 | 25400.16 | 48639.68 |
| Request Latency (ms) | 827.21 | 15479.23 | 26170.88 | 49836.24 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.203 | 3.784 | 3.785 | 3.972 |
| Output Token Throughput (Tok/s) | 120.15 | 377.76 | 377.81 | 396.59 |

### H200 NVL

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 268.54 | 6311.31 | 11408.14 | 21786.00 |
| Request Latency (ms) | 268.54 | 6311.31 | 11408.14 | 21786.00 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.697 | 9.261 | 8.684 | 9.095 |
| Output Token Throughput (Tok/s) | 3.70 | 9.26 | 8.68 | 9.09 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 551.53 | 14805.43 | 25455.69 | 50356.21 |
| Request Latency (ms) | 551.53 | 14805.43 | 25455.69 | 50356.21 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.801 | 3.918 | 3.826 | 3.863 |
| Output Token Throughput (Tok/s) | 1.80 | 3.92 | 3.83 | 3.86 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 278.24 | 5744.65 | 11225.89 | 21690.55 |
| Request Latency (ms) | 482.05 | 6416.05 | 11838.94 | 22429.58 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.065 | 9.263 | 8.657 | 9.030 |
| Output Token Throughput (Tok/s) | 206.46 | 925.46 | 864.62 | 902.18 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 562.61 | 14594.01 | 25041.96 | 50417.89 |
| Request Latency (ms) | 778.97 | 15043.44 | 25500.76 | 50881.24 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.277 | 3.880 | 3.870 | 3.844 |
| Output Token Throughput (Tok/s) | 127.55 | 387.30 | 386.24 | 383.59 |

## Enterprise

These runs use **standalone vLLM 0.34.0**. Request counts were unavailable.

### DGX Spark GB10

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 636.09 | 30387.76 | 53909.14 | 109394.07 |
| Request Latency (ms) | 636.09 | 30387.76 | 53909.14 | 109394.07 |
| Request Throughput (Req/s) | 1.567 | 1.910 | 1.829 | 1.787 |
| Output Token Throughput (Tok/s) | 1.57 | 1.91 | 1.83 | 1.79 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1352.39 | 71198.49 | 117005.67 | 281376.23 |
| Request Latency (ms) | 1352.39 | 71198.49 | 117005.67 | 281376.23 |
| Request Throughput (Req/s) | 0.738 | 0.821 | 0.837 | 0.693 |
| Output Token Throughput (Tok/s) | 0.74 | 0.82 | 0.84 | 0.69 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 663.21 | 21347.73 | 69738.74 | 172784.57 |
| Request Latency (ms) | 1860.87 | 59611.58 | 107899.56 | 214187.60 |
| Request Throughput (Req/s) | 0.537 | 1.051 | 1.037 | 0.982 |
| Output Token Throughput (Tok/s) | 53.61 | 104.98 | 103.64 | 98.17 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1357.39 | 75555.94 | 202868.71 | 425371.09 |
| Request Latency (ms) | 2811.87 | 114941.82 | 228130.89 | 430396.44 |
| Request Throughput (Req/s) | 0.355 | 0.529 | 0.445 | 0.451 |
| Output Token Throughput (Tok/s) | 35.47 | 52.80 | 44.47 | 44.98 |

### DGX Station GB300

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 183.85 | 7446.46 | 12468.52 | 24791.44 |
| Request Latency (ms) | 183.85 | 7446.46 | 12468.52 | 24791.44 |
| Request Throughput (Req/s) | 5.384 | 7.752 | 7.737 | 7.770 |
| Output Token Throughput (Tok/s) | 5.38 | 7.75 | 7.74 | 7.77 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 346.40 | 14554.15 | 24471.85 | 48657.70 |
| Request Latency (ms) | 346.40 | 14554.15 | 24471.85 | 48657.70 |
| Request Throughput (Req/s) | 2.873 | 3.964 | 3.939 | 3.954 |
| Output Token Throughput (Tok/s) | 2.87 | 3.96 | 3.94 | 3.95 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 186.48 | 7470.48 | 12716.89 | 25277.90 |
| Request Latency (ms) | 332.32 | 7659.18 | 12908.39 | 25465.87 |
| Request Throughput (Req/s) | 2.993 | 7.556 | 7.511 | 7.604 |
| Output Token Throughput (Tok/s) | 299.24 | 755.09 | 750.54 | 759.79 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 353.32 | 14471.65 | 24427.64 | 48335.35 |
| Request Latency (ms) | 504.67 | 14622.31 | 24582.70 | 48485.65 |
| Request Throughput (Req/s) | 1.973 | 3.951 | 3.924 | 3.979 |
| Output Token Throughput (Tok/s) | 197.06 | 394.52 | 391.74 | 397.10 |

### RTX PRO 5000 72GB

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 355.02 | 10372.09 | 17201.29 | 34847.20 |
| Request Latency (ms) | 355.02 | 10372.09 | 17201.29 | 34847.20 |
| Request Throughput (Req/s) | 2.790 | 5.582 | 5.622 | 5.527 |
| Output Token Throughput (Tok/s) | 2.79 | 5.58 | 5.62 | 5.53 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 766.23 | 22734.58 | 37917.09 | 75700.49 |
| Request Latency (ms) | 766.23 | 22734.58 | 37917.09 | 75700.49 |
| Request Throughput (Req/s) | 1.299 | 2.545 | 2.548 | 2.548 |
| Output Token Throughput (Tok/s) | 1.30 | 2.55 | 2.55 | 2.55 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 344.03 | 3281.83 | 9018.88 | 32947.65 |
| Request Latency (ms) | 654.57 | 14978.39 | 30389.47 | 57182.92 |
| Request Throughput (Req/s) | 1.524 | 4.258 | 4.099 | 4.031 |
| Output Token Throughput (Tok/s) | 152.21 | 425.44 | 409.45 | 402.78 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 773.57 | 6785.77 | 34156.54 | 83162.68 |
| Request Latency (ms) | 1124.54 | 32355.49 | 59217.47 | 109669.88 |
| Request Throughput (Req/s) | 0.886 | 1.958 | 1.953 | 1.956 |
| Output Token Throughput (Tok/s) | 88.36 | 195.41 | 194.97 | 195.29 |

### RTX PRO 6000 Blackwell Workstation Edition

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 291.22 | 8032.43 | 13407.64 | 28956.17 |
| Request Latency (ms) | 291.22 | 8032.43 | 13407.64 | 28956.17 |
| Request Throughput (Req/s) | 3.396 | 7.194 | 7.207 | 6.675 |
| Output Token Throughput (Tok/s) | 3.40 | 7.19 | 7.21 | 6.67 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 602.56 | 18463.42 | 30341.22 | 61144.19 |
| Request Latency (ms) | 602.56 | 18463.42 | 30341.22 | 61144.19 |
| Request Throughput (Req/s) | 1.650 | 3.127 | 3.180 | 3.150 |
| Output Token Throughput (Tok/s) | 1.65 | 3.13 | 3.18 | 3.15 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 277.10 | 6449.37 | 12999.77 | 23755.29 |
| Request Latency (ms) | 527.22 | 8735.98 | 15135.87 | 34256.21 |
| Request Throughput (Req/s) | 1.890 | 6.929 | 6.883 | 6.808 |
| Output Token Throughput (Tok/s) | 188.97 | 692.26 | 687.83 | 680.32 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 625.18 | 16214.15 | 28998.28 | 60359.39 |
| Request Latency (ms) | 905.80 | 18454.63 | 31204.91 | 62360.45 |
| Request Throughput (Req/s) | 1.100 | 3.189 | 3.203 | 3.129 |
| Output Token Throughput (Tok/s) | 109.81 | 318.27 | 319.84 | 312.47 |

## Embedded

Embedded runs use standalone vLLM 0.31.1rc1, AIPerf 0.11.0, and JetPack 7.2.1 with MAXN and `jetson_clocks`. The T3000 results use a T5000 flashed with the T3000 emulation configuration (32 GB, 8 CPUs, 12 SMs).

On Thor, set `VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel` and `VLLM_USE_FLASHINFER_SAMPLER=0` to select the measured CUTLASS FP8 path. Orin uses weight-only W8A16. GPU memory utilization is 0.7 on Orin, 0.6 on T5000, and 0.5 on the T3000 emulation. The embedded vLLM serving arguments are `--dtype auto --kv-cache-dtype auto --tensor-parallel-size 1 --max-model-len 16384 --reasoning-parser qwen3 --trust-remote-code --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"video": 1}' --media-io-kwargs '{"video":{"num_frames": -1}}'`.

### Jetson AGX Thor T5000

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 608.26 | 24864.64 |
| Request Latency (ms) | 608.26 | 24864.64 |
| Request Count (requests) | 50 | 313 |
| Request Throughput (Req/s) | 1.640 | 2.273 |
| Output Token Throughput (Tok/s) | 1.64 | 2.27 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1306.56 | 57030.77 |
| Request Latency (ms) | 1306.56 | 57030.77 |
| Request Count (requests) | 48 | 296 |
| Request Throughput (Req/s) | 0.734 | 0.945 |
| Output Token Throughput (Tok/s) | 0.73 | 0.95 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 619.54 | 17734.28 |
| Request Latency (ms) | 1712.61 | 49999.31 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.583 | 1.251 |
| Output Token Throughput (Tok/s) | 58.26 | 124.98 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1314.81 | 64313.64 |
| Request Latency (ms) | 2596.80 | 98177.74 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.385 | 0.619 |
| Output Token Throughput (Tok/s) | 38.35 | 61.79 |

### Jetson AGX Thor T3000 (emulated)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1038.85 | 47597.99 |
| Request Latency (ms) | 1038.85 | 47597.99 |
| Request Count (requests) | 50 | 314 |
| Request Throughput (Req/s) | 0.961 | 1.192 |
| Output Token Throughput (Tok/s) | 0.96 | 1.19 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 2310.60 | 110941.91 |
| Request Latency (ms) | 2310.60 | 110941.91 |
| Request Count (requests) | 45 | 297 |
| Request Throughput (Req/s) | 0.389 | 0.485 |
| Output Token Throughput (Tok/s) | 0.39 | 0.49 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1052.90 | 54597.19 |
| Request Latency (ms) | 2277.55 | 70169.26 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.438 | 0.851 |
| Output Token Throughput (Tok/s) | 43.81 | 85.03 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 2332.25 | 140954.08 |
| Request Latency (ms) | 3770.60 | 156632.75 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.265 | 0.375 |
| Output Token Throughput (Tok/s) | 26.37 | 37.39 |

### Jetson AGX Orin 64GB

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1808.36 | 87610.57 |
| Request Latency (ms) | 1808.36 | 87610.57 |
| Request Count (requests) | 50 | 318 |
| Request Throughput (Req/s) | 0.552 | 0.656 |
| Output Token Throughput (Tok/s) | 0.55 | 0.66 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 3786.14 | 189672.57 |
| Request Latency (ms) | 3786.14 | 189672.57 |
| Request Count (requests) | 46 | 299 |
| Request Throughput (Req/s) | 0.243 | 0.287 |
| Output Token Throughput (Tok/s) | 0.24 | 0.29 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1810.98 | 49675.04 |
| Request Latency (ms) | 3399.35 | 136904.15 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.294 | 0.459 |
| Output Token Throughput (Tok/s) | 29.35 | 45.90 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 3784.90 | 183333.56 |
| Request Latency (ms) | 5669.55 | 278371.74 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.176 | 0.219 |
| Output Token Throughput (Tok/s) | 17.59 | 21.88 |

## NIM serving

Datacenter NIM 2.2.0 uses the default preset on one GPU with prefix reuse and the multimodal preprocessor cache disabled. Request Count gives the recorded requests. Some one-token runs returned empty replies. The counts do not identify all affected runs, so use the 100-token rows for comparisons. See also [embedded NIM](#nim-embedded).

### NIM default

#### RTX PRO 6000 Blackwell Server Edition (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 134.64 | 4721.93 | 8060.86 | 16348.61 |
| Request Latency (ms) | 134.64 | 4721.93 | 8060.86 | 16348.61 |
| Request Count (requests) | 50 | 319 | 256 | 510 |
| Request Throughput (Req/s) | 7.309 | 12.425 | 12.495 | 12.139 |
| Output Token Throughput (Tok/s) | 7.31 | 12.42 | 12.50 | 12.14 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 314.07 | 9405.31 | 16209.40 | 32566.24 |
| Request Latency (ms) | 314.07 | 9405.31 | 16209.40 | 32566.24 |
| Request Count (requests) | 50 | 320 | 254 | 510 |
| Request Throughput (Req/s) | 3.147 | 6.208 | 6.084 | 6.038 |
| Output Token Throughput (Tok/s) | 3.15 | 6.21 | 6.08 | 6.04 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 143.06 | 1826.97 | 4598.43 | 7683.83 |
| Request Latency (ms) | 305.25 | 6005.94 | 11582.36 | 23969.93 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.252 | 10.468 | 10.676 | 10.476 |
| Output Token Throughput (Tok/s) | 324.98 | 1046.27 | 1067.11 | 1046.55 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 308.72 | 3633.43 | 9753.56 | 25125.32 |
| Request Latency (ms) | 482.38 | 12403.49 | 24656.78 | 43166.09 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.063 | 5.062 | 5.082 | 5.446 |
| Output Token Throughput (Tok/s) | 206.22 | 505.84 | 507.54 | 544.01 |

#### H20 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 248.08 | 9956.03 | 17000.10 | 34123.42 |
| Request Latency (ms) | 248.08 | 9956.03 | 17000.10 | 34123.42 |
| Request Count (requests) | 50 | 320 | 256 | 508 |
| Request Throughput (Req/s) | 3.987 | 5.886 | 5.922 | 5.777 |
| Output Token Throughput (Tok/s) | 3.99 | 5.89 | 5.92 | 5.78 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 538.61 | 19824.24 | 33627.05 | 66535.92 |
| Request Latency (ms) | 538.61 | 19824.24 | 33627.05 | 66535.92 |
| Request Count (requests) | 50 | 319 | 254 | 510 |
| Request Throughput (Req/s) | 1.839 | 2.941 | 2.919 | 2.947 |
| Output Token Throughput (Tok/s) | 1.84 | 2.94 | 2.92 | 2.95 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 255.45 | 3840.65 | 7662.49 | 15221.23 |
| Request Latency (ms) | 361.44 | 11587.97 | 23203.10 | 46693.28 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.750 | 5.452 | 5.447 | 5.422 |
| Output Token Throughput (Tok/s) | 274.83 | 544.82 | 544.41 | 541.99 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 524.89 | 9067.70 | 14919.84 | 50134.87 |
| Request Latency (ms) | 644.64 | 22296.45 | 45774.79 | 85098.31 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.545 | 2.769 | 2.774 | 2.797 |
| Output Token Throughput (Tok/s) | 154.34 | 276.63 | 277.04 | 279.37 |

#### H100 80GB HBM3 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 125.78 | 3396.04 | 6637.92 | 11512.65 |
| Request Latency (ms) | 125.78 | 3396.04 | 6637.92 | 11512.65 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.790 | 17.038 | 14.840 | 17.044 |
| Output Token Throughput (Tok/s) | 7.79 | 17.04 | 14.84 | 17.04 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 312.08 | 7634.99 | 13319.39 | 23600.79 |
| Request Latency (ms) | 312.08 | 7634.99 | 13319.39 | 23600.79 |
| Request Count (requests) | 50 | 318 | 256 | 512 |
| Request Throughput (Req/s) | 3.148 | 7.516 | 7.274 | 8.230 |
| Output Token Throughput (Tok/s) | 3.15 | 7.52 | 7.27 | 8.23 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 138.46 | 2586.56 | 4755.91 | 13436.59 |
| Request Latency (ms) | 262.01 | 4044.81 | 7112.48 | 14395.43 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.780 | 14.793 | 15.678 | 13.398 |
| Output Token Throughput (Tok/s) | 377.88 | 1478.11 | 1566.86 | 1338.04 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 275.19 | 6942.02 | 12172.75 | 23678.12 |
| Request Latency (ms) | 399.72 | 7839.29 | 13141.83 | 25310.11 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.486 | 7.406 | 7.580 | 7.895 |
| Output Token Throughput (Tok/s) | 248.37 | 740.01 | 757.27 | 788.77 |

#### H200 141GB HBM3e (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 135.26 | 3396.01 | 5679.93 | 11727.36 |
| Request Latency (ms) | 135.26 | 3396.01 | 5679.93 | 11727.36 |
| Request Count (requests) | 50 | 316 | 256 | 510 |
| Request Throughput (Req/s) | 7.263 | 16.952 | 17.342 | 16.758 |
| Output Token Throughput (Tok/s) | 7.26 | 16.95 | 17.34 | 16.76 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 275.39 | 7456.09 | 13010.02 | 23300.10 |
| Request Latency (ms) | 275.39 | 7456.09 | 13010.02 | 23300.10 |
| Request Count (requests) | 50 | 320 | 256 | 510 |
| Request Throughput (Req/s) | 3.573 | 7.755 | 7.470 | 8.277 |
| Output Token Throughput (Tok/s) | 3.57 | 7.75 | 7.47 | 8.28 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 136.89 | 2750.53 | 5467.22 | 10057.39 |
| Request Latency (ms) | 242.73 | 3909.83 | 7208.03 | 15000.18 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.077 | 14.915 | 15.656 | 16.311 |
| Output Token Throughput (Tok/s) | 407.66 | 1490.45 | 1565.21 | 1629.25 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 287.83 | 6418.38 | 13162.49 | 20756.48 |
| Request Latency (ms) | 398.37 | 7356.55 | 13649.49 | 24980.78 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.494 | 7.925 | 7.161 | 8.515 |
| Output Token Throughput (Tok/s) | 249.36 | 792.07 | 715.52 | 850.87 |

#### H100 NVL (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 131.26 | 4192.71 | 7064.90 | 14194.20 |
| Request Latency (ms) | 131.26 | 4192.71 | 7064.90 | 14194.20 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 7.484 | 14.052 | 13.948 | 13.692 |
| Output Token Throughput (Tok/s) | 7.48 | 14.05 | 13.95 | 13.69 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 288.03 | 8430.22 | 14225.93 | 28627.54 |
| Request Latency (ms) | 288.03 | 8430.22 | 14225.93 | 28627.54 |
| Request Count (requests) | 50 | 318 | 256 | 509 |
| Request Throughput (Req/s) | 3.425 | 6.927 | 7.013 | 6.953 |
| Output Token Throughput (Tok/s) | 3.42 | 6.93 | 7.01 | 6.95 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 128.81 | 3158.06 | 5348.37 | 7535.99 |
| Request Latency (ms) | 257.86 | 5044.36 | 8727.92 | 18502.61 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.846 | 12.121 | 12.345 | 12.462 |
| Output Token Throughput (Tok/s) | 384.60 | 1210.69 | 1233.53 | 1245.49 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 283.33 | 5133.08 | 8478.44 | 21390.21 |
| Request Latency (ms) | 404.04 | 9502.87 | 18328.78 | 36659.49 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.461 | 6.516 | 6.489 | 6.478 |
| Output Token Throughput (Tok/s) | 246.07 | 651.05 | 648.09 | 647.40 |

#### H200 NVL (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 121.91 | 3399.21 | 5599.16 | 11369.97 |
| Request Latency (ms) | 121.91 | 3399.21 | 5599.16 | 11369.97 |
| Request Count (requests) | 50 | 318 | 255 | 509 |
| Request Throughput (Req/s) | 8.000 | 17.176 | 17.433 | 16.950 |
| Output Token Throughput (Tok/s) | 8.00 | 17.18 | 17.43 | 16.95 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 275.16 | 7039.94 | 11471.59 | 22281.10 |
| Request Latency (ms) | 275.16 | 7039.94 | 11471.59 | 22281.10 |
| Request Count (requests) | 50 | 317 | 256 | 511 |
| Request Throughput (Req/s) | 3.583 | 8.287 | 8.563 | 8.712 |
| Output Token Throughput (Tok/s) | 3.58 | 8.29 | 8.56 | 8.71 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 118.21 | 2745.81 | 4429.52 | 9954.93 |
| Request Latency (ms) | 227.44 | 4100.81 | 6737.64 | 13327.85 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.355 | 14.232 | 14.594 | 14.524 |
| Output Token Throughput (Tok/s) | 435.60 | 1422.09 | 1458.93 | 1451.85 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 264.38 | 3716.00 | 6594.39 | 16203.66 |
| Request Latency (ms) | 375.01 | 7758.88 | 15049.83 | 27583.94 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.650 | 8.183 | 8.127 | 8.105 |
| Output Token Throughput (Tok/s) | 265.03 | 817.70 | 812.05 | 809.90 |

### NIM embedded

These are separate **NIM 2.2.0** measurements, using one integrated platform, `NIM_MODEL_TYPE=reasoner`, `NIM_MODEL_VARIANT=edge`, and `NIM_PRECISION=fp8`. The request contains 50 text tokens and a 30-second video at the stated FPS.

**H.264 / NVDEC**

On Thor, Edge NIM uses video-token pruning 0.6 with `vidcom2` and both request caches disabled. H.264 uses NVDEC. All four T3000 configurations at concurrency 64 ran out of memory (OOM). Where Request Count is below the planned 50 or 320, metrics cover replies with content.

[Jetson AGX Thor T5000](#jetson-agx-thor-t5000-nim) · [Jetson AGX Thor T3000 (emulated)](#jetson-agx-thor-t3000-emulated-nim)

#### Jetson AGX Thor T5000 (NIM)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 366.60 | 20728.63 |
| Request Latency (ms) | 366.60 | 20728.63 |
| Request Count (requests) | 50 | 319 |
| Request Throughput (Req/s) | 2.711 | 2.826 |
| Output Token Throughput (Tok/s) | 2.71 | 2.83 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 727.32 | 42875.51 |
| Request Latency (ms) | 727.32 | 42875.51 |
| Request Count (requests) | 50 | 319 |
| Request Throughput (Req/s) | 1.370 | 1.357 |
| Output Token Throughput (Tok/s) | 1.37 | 1.36 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 391.00 | 4849.42 |
| Request Latency (ms) | 1081.95 | 26453.40 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.921 | 2.391 |
| Output Token Throughput (Tok/s) | 92.09 | 238.95 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 741.12 | 9815.41 |
| Request Latency (ms) | 1431.79 | 52984.12 |
| Request Count (requests) | 50 | 320 |
| Request Throughput (Req/s) | 0.697 | 1.196 |
| Output Token Throughput (Tok/s) | 69.65 | 119.41 |

#### Jetson AGX Thor T3000 (emulated, NIM)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 695.08 | OOM |
| Request Latency (ms) | 695.08 | OOM |
| Request Count (requests) | 50 | OOM |
| Request Throughput (Req/s) | 1.433 | OOM |
| Output Token Throughput (Tok/s) | 1.43 | OOM |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1408.97 | OOM |
| Request Latency (ms) | 1408.97 | OOM |
| Request Count (requests) | 50 | OOM |
| Request Throughput (Req/s) | 0.707 | OOM |
| Output Token Throughput (Tok/s) | 0.71 | OOM |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 711.12 | OOM |
| Request Latency (ms) | 1477.80 | OOM |
| Request Count (requests) | 50 | OOM |
| Request Throughput (Req/s) | 0.675 | OOM |
| Output Token Throughput (Tok/s) | 67.50 | OOM |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 |
|---|---:|---:|
| Time To First Token (ms) | 1450.24 | OOM |
| Request Latency (ms) | 2163.20 | OOM |
| Request Count (requests) | 50 | OOM |
| Request Throughput (Req/s) | 0.462 | OOM |
| Output Token Throughput (Tok/s) | 46.03 | OOM |
