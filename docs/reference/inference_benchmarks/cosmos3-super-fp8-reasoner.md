# Cosmos3-Super-FP8 Reasoner Inference Benchmarks

[Back to the inference benchmark index](../inference_benchmarks.md)

The published tables below measure text output through **vLLM** and, in a separate section, **NIM** with FP8 weights. Latencies are milliseconds; request and output-token throughput are per second. Lower latency and higher throughput are better. GPU counts are shown for each system. Concurrency is the number of simultaneous client requests.

KV-cache precision is separate from model-weight precision. Blank cells have no validated published measurement and must not be read as lack of support.

See [measurement settings and reproduction limits](benchmark_methodology.md). Displayed values are rounded. Trailing zeros do not imply additional measurement accuracy.

Serving measurements use AIPerf. Each request uses 50 text input tokens and one 374×374, 30-second synthetic video at 1 or 2 FPS. Requested output length is 1 or 100 tokens.

[Datacenter vLLM](#datacenter) · [NIM 2.2.0](#nim-serving) · [Single-token presets](#nim-ttft)

**NIM 2.2.0 vs standalone vLLM 0.34.0**

NIM delivered higher request throughput in all 48 matched single-GPU configurations, with a median of 1.65× vLLM's.

| GPU | NIM faster | NIM / vLLM throughput (median) | Results |
|---|---:|---:|---|
| B200 | 16/16 | 1.61× | [vLLM](#b200-1-gpu) · [NIM](#b200-default) |
| B300 | 16/16 | 1.31× | [vLLM](#b300-1-gpu) · [NIM](#b300-default) |
| GB300 | 16/16 | 2.04× | [vLLM](#gb300-1-gpu) · [NIM](#gb300-default) |
| **All** | **48/48** | **1.65×** | |

Each ratio compares request throughput for the same GPU, video rate, output length and concurrency. Multi-GPU vLLM results have no NIM counterpart.

## Datacenter

These runs use **standalone vLLM 0.34.0** and AIPerf 0.7.0 with prefix caching and the multimodal processor cache disabled.

GPU counts indicate tensor parallelism. Rates are totals for the listed configuration.

### RTX PRO 6000 Blackwell Server Edition (1 GPU)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 419.85 | 16240.10 | 27141.13 | 54328.62 |
| Request Latency (ms) | 419.85 | 16240.10 | 27141.13 | 54328.62 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.372 | 3.575 | 3.582 | 3.557 |
| Output Token Throughput (Tok/s) | 2.37 | 3.58 | 3.58 | 3.56 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 825.79 | 34543.19 | 58062.36 | 115299.52 |
| Request Latency (ms) | 825.79 | 34543.19 | 58062.36 | 115299.52 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.208 | 1.676 | 1.669 | 1.677 |
| Output Token Throughput (Tok/s) | 1.21 | 1.68 | 1.67 | 1.68 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 422.29 | 5939.31 | 21455.81 | 59434.85 |
| Request Latency (ms) | 2989.99 | 23754.09 | 46218.92 | 86146.70 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.334 | 2.687 | 2.547 | 2.544 |
| Output Token Throughput (Tok/s) | 33.41 | 268.31 | 254.65 | 254.18 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 829.22 | 20661.84 | 58975.93 | 134411.99 |
| Request Latency (ms) | 3438.14 | 48701.50 | 86657.51 | 163291.23 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.291 | 1.283 | 1.271 | 1.271 |
| Output Token Throughput (Tok/s) | 29.07 | 128.21 | 127.05 | 127.04 |

### H20 (2 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 550.78 | 20697.44 | 34657.09 | 68916.77 |
| Request Latency (ms) | 550.78 | 20697.44 | 34657.09 | 68916.77 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.809 | 2.806 | 2.809 | 2.808 |
| Output Token Throughput (Tok/s) | 1.81 | 2.81 | 2.81 | 2.81 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1018.61 | 43158.93 | 72605.96 | 143998.54 |
| Request Latency (ms) | 1018.61 | 43158.93 | 72605.96 | 143998.54 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.979 | 1.342 | 1.336 | 1.343 |
| Output Token Throughput (Tok/s) | 0.98 | 1.34 | 1.34 | 1.34 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 552.89 | 11818.57 | 15736.98 | 35160.02 |
| Request Latency (ms) | 1424.30 | 25796.96 | 50756.09 | 101285.13 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.701 | 2.477 | 2.510 | 2.473 |
| Output Token Throughput (Tok/s) | 69.92 | 247.27 | 250.46 | 246.77 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 1050.16 | 13917.83 | 34980.46 | 113563.64 |
| Request Latency (ms) | 1939.76 | 51912.97 | 103911.52 | 191154.27 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.515 | 1.231 | 1.212 | 1.217 |
| Output Token Throughput (Tok/s) | 51.43 | 122.96 | 121.13 | 121.62 |

### H20 (8 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 293.94 | 6861.01 | 11628.26 | 22772.05 |
| Request Latency (ms) | 293.94 | 6861.01 | 11628.26 | 22772.05 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.375 | 8.471 | 8.405 | 8.512 |
| Output Token Throughput (Tok/s) | 3.37 | 8.47 | 8.40 | 8.51 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 553.26 | 14348.15 | 23934.04 | 47405.53 |
| Request Latency (ms) | 553.26 | 14348.15 | 23934.04 | 47405.53 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.800 | 4.040 | 4.059 | 4.083 |
| Output Token Throughput (Tok/s) | 1.80 | 4.04 | 4.06 | 4.08 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 293.70 | 4533.84 | 8398.21 | 12317.62 |
| Request Latency (ms) | 778.07 | 9161.81 | 17319.37 | 33387.27 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.281 | 6.972 | 7.346 | 7.591 |
| Output Token Throughput (Tok/s) | 128.04 | 696.45 | 733.75 | 758.12 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 532.74 | 8777.60 | 11506.97 | 30985.59 |
| Request Latency (ms) | 1032.90 | 17736.07 | 34237.21 | 64429.08 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.966 | 3.600 | 3.708 | 3.762 |
| Output Token Throughput (Tok/s) | 96.42 | 359.77 | 370.66 | 375.83 |

### H100 80GB HBM3 (2 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 288.48 | 6416.54 | 10819.82 | 21363.82 |
| Request Latency (ms) | 288.48 | 6416.54 | 10819.82 | 21363.82 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.441 | 9.056 | 9.018 | 9.068 |
| Output Token Throughput (Tok/s) | 3.44 | 9.06 | 9.02 | 9.07 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 477.49 | 13277.52 | 22402.21 | 44488.41 |
| Request Latency (ms) | 477.49 | 13277.52 | 22402.21 | 44488.41 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.085 | 4.359 | 4.335 | 4.348 |
| Output Token Throughput (Tok/s) | 2.08 | 4.36 | 4.33 | 4.35 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 283.74 | 3748.55 | 6430.37 | 14248.47 |
| Request Latency (ms) | 1133.82 | 8825.05 | 16528.11 | 31626.24 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.880 | 7.232 | 7.680 | 7.624 |
| Output Token Throughput (Tok/s) | 87.78 | 721.03 | 766.77 | 760.88 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 506.95 | 6143.29 | 14285.22 | 39406.33 |
| Request Latency (ms) | 1368.02 | 16865.86 | 32248.58 | 58948.14 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.730 | 3.781 | 3.762 | 3.793 |
| Output Token Throughput (Tok/s) | 72.87 | 377.77 | 375.62 | 379.14 |

### H100 80GB HBM3 (8 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 221.94 | 3334.39 | 5750.03 | 11292.36 |
| Request Latency (ms) | 221.94 | 3334.39 | 5750.03 | 11292.36 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.463 | 17.571 | 17.502 | 17.688 |
| Output Token Throughput (Tok/s) | 4.46 | 17.57 | 17.50 | 17.69 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 404.31 | 6323.77 | 11000.59 | 21790.79 |
| Request Latency (ms) | 404.31 | 6323.77 | 11000.59 | 21790.79 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.460 | 9.182 | 8.954 | 8.987 |
| Output Token Throughput (Tok/s) | 2.46 | 9.18 | 8.95 | 8.99 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 221.30 | 2172.81 | 4793.27 | 9256.47 |
| Request Latency (ms) | 667.87 | 4741.14 | 8995.85 | 15743.39 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.492 | 12.951 | 14.031 | 14.670 |
| Output Token Throughput (Tok/s) | 148.98 | 1290.40 | 1401.66 | 1464.31 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 375.44 | 4466.84 | 7824.68 | 14225.52 |
| Request Latency (ms) | 827.91 | 8645.87 | 15918.85 | 28807.49 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.204 | 7.378 | 7.949 | 8.399 |
| Output Token Throughput (Tok/s) | 120.33 | 737.35 | 794.23 | 839.69 |

### H200 141GB HBM3e (2 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 270.07 | 6321.12 | 10619.47 | 21008.76 |
| Request Latency (ms) | 270.07 | 6321.12 | 10619.47 | 21008.76 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.673 | 9.200 | 9.193 | 9.234 |
| Output Token Throughput (Tok/s) | 3.67 | 9.20 | 9.19 | 9.23 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 503.00 | 13002.50 | 21904.79 | 43478.59 |
| Request Latency (ms) | 503.00 | 13002.50 | 21904.79 | 43478.59 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.968 | 4.454 | 4.437 | 4.454 |
| Output Token Throughput (Tok/s) | 1.97 | 4.45 | 4.44 | 4.45 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 272.11 | 4138.71 | 7542.66 | 8456.60 |
| Request Latency (ms) | 974.43 | 8494.35 | 15926.61 | 31007.01 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.024 | 7.515 | 7.978 | 8.165 |
| Output Token Throughput (Tok/s) | 102.27 | 749.83 | 796.31 | 814.65 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 496.77 | 7248.25 | 9949.38 | 28739.51 |
| Request Latency (ms) | 1208.26 | 16219.32 | 31449.20 | 59984.47 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.826 | 3.933 | 4.028 | 4.040 |
| Output Token Throughput (Tok/s) | 82.45 | 392.95 | 402.67 | 403.65 |

### H200 141GB HBM3e (8 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 221.09 | 3084.45 | 6011.41 | 11067.03 |
| Request Latency (ms) | 221.09 | 3084.45 | 6011.41 | 11067.03 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.476 | 18.968 | 17.061 | 18.160 |
| Output Token Throughput (Tok/s) | 4.48 | 18.97 | 17.06 | 18.16 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 403.71 | 6332.59 | 10880.54 | 21750.80 |
| Request Latency (ms) | 403.71 | 6332.59 | 10880.54 | 21750.80 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.464 | 9.151 | 9.091 | 9.115 |
| Output Token Throughput (Tok/s) | 2.46 | 9.15 | 9.09 | 9.12 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 217.32 | 2276.63 | 4441.04 | 9032.92 |
| Request Latency (ms) | 630.19 | 4604.31 | 8285.69 | 14758.74 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.580 | 13.274 | 14.630 | 15.193 |
| Output Token Throughput (Tok/s) | 157.69 | 1325.52 | 1461.61 | 1516.84 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 366.90 | 4251.64 | 7851.01 | 14525.38 |
| Request Latency (ms) | 785.01 | 8089.52 | 15141.78 | 27878.36 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.270 | 7.883 | 8.362 | 8.714 |
| Output Token Throughput (Tok/s) | 126.96 | 788.09 | 835.97 | 870.90 |

### H100 NVL (2 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 289.87 | 10185.60 | 17036.82 | 34236.04 |
| Request Latency (ms) | 289.87 | 10185.60 | 17036.82 | 34236.04 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.430 | 5.701 | 5.701 | 5.642 |
| Output Token Throughput (Tok/s) | 3.43 | 5.70 | 5.70 | 5.64 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 550.55 | 20814.82 | 34749.22 | 69721.33 |
| Request Latency (ms) | 550.55 | 20814.82 | 34749.22 | 69721.33 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.810 | 2.782 | 2.794 | 2.778 |
| Output Token Throughput (Tok/s) | 1.81 | 2.78 | 2.79 | 2.78 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 295.50 | 6323.69 | 9765.00 | 18162.59 |
| Request Latency (ms) | 1112.70 | 13086.59 | 25351.12 | 50509.07 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.897 | 4.881 | 5.020 | 4.945 |
| Output Token Throughput (Tok/s) | 89.52 | 487.22 | 501.32 | 493.45 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 552.41 | 8673.25 | 17383.27 | 56433.37 |
| Request Latency (ms) | 1381.81 | 25572.25 | 50501.32 | 93746.27 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.723 | 2.497 | 2.482 | 2.470 |
| Output Token Throughput (Tok/s) | 72.19 | 249.54 | 248.05 | 246.82 |

### H100 NVL (8 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 462.02 | 18703.32 | 31370.22 | 62269.41 |
| Request Latency (ms) | 462.02 | 18703.32 | 31370.22 | 62269.41 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.155 | 3.106 | 3.101 | 3.107 |
| Output Token Throughput (Tok/s) | 2.16 | 3.11 | 3.10 | 3.11 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 894.64 | 37148.52 | 63095.70 | 124371.46 |
| Request Latency (ms) | 894.64 | 37148.52 | 63095.70 | 124371.46 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.116 | 1.559 | 1.543 | 1.558 |
| Output Token Throughput (Tok/s) | 1.12 | 1.56 | 1.54 | 1.56 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 469.97 | 7978.37 | 14896.65 | 27605.71 |
| Request Latency (ms) | 1535.55 | 23706.23 | 45174.50 | 86458.79 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.650 | 2.662 | 2.755 | 2.897 |
| Output Token Throughput (Tok/s) | 65.00 | 265.81 | 275.19 | 289.41 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 906.80 | 13382.80 | 26542.90 | 78109.63 |
| Request Latency (ms) | 1979.09 | 44452.86 | 86451.26 | 161731.39 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.505 | 1.416 | 1.430 | 1.479 |
| Output Token Throughput (Tok/s) | 50.41 | 141.49 | 143.04 | 147.77 |

### H200 NVL (2 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 283.13 | 8129.78 | 13665.82 | 27177.08 |
| Request Latency (ms) | 283.13 | 8129.78 | 13665.82 | 27177.08 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.509 | 7.146 | 7.135 | 7.118 |
| Output Token Throughput (Tok/s) | 3.51 | 7.15 | 7.13 | 7.12 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 507.94 | 16522.71 | 27623.38 | 55323.47 |
| Request Latency (ms) | 507.94 | 16522.71 | 27623.38 | 55323.47 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.962 | 3.504 | 3.510 | 3.496 |
| Output Token Throughput (Tok/s) | 1.96 | 3.50 | 3.51 | 3.50 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 286.02 | 5151.39 | 9380.32 | 11697.41 |
| Request Latency (ms) | 1048.35 | 10560.35 | 20052.05 | 39585.89 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.952 | 6.047 | 6.344 | 6.409 |
| Output Token Throughput (Tok/s) | 94.81 | 603.90 | 633.24 | 639.69 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 501.83 | 8592.10 | 13397.03 | 36171.21 |
| Request Latency (ms) | 1276.05 | 20195.86 | 39471.43 | 75331.30 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.782 | 3.160 | 3.214 | 3.222 |
| Output Token Throughput (Tok/s) | 78.21 | 315.89 | 321.11 | 321.99 |

### H200 NVL (8 GPUs)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 338.86 | 8842.78 | 14858.97 | 29433.33 |
| Request Latency (ms) | 338.86 | 8842.78 | 14858.97 | 29433.33 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.936 | 6.572 | 6.566 | 6.567 |
| Output Token Throughput (Tok/s) | 2.94 | 6.57 | 6.57 | 6.57 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 573.20 | 18030.31 | 30362.67 | 60877.08 |
| Request Latency (ms) | 573.20 | 18030.31 | 30362.67 | 60877.08 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.739 | 3.215 | 3.209 | 3.194 |
| Output Token Throughput (Tok/s) | 1.74 | 3.21 | 3.21 | 3.19 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 341.75 | 3891.59 | 7725.59 | 11702.32 |
| Request Latency (ms) | 1369.57 | 12775.83 | 23123.97 | 43053.42 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.729 | 4.870 | 5.216 | 5.658 |
| Output Token Throughput (Tok/s) | 72.91 | 486.68 | 521.28 | 565.50 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 595.36 | 6671.92 | 12663.83 | 38487.68 |
| Request Latency (ms) | 1643.13 | 23106.30 | 42818.85 | 79476.37 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.608 | 2.673 | 2.768 | 2.925 |
| Output Token Throughput (Tok/s) | 60.75 | 267.25 | 276.55 | 292.22 |

### B200 (1 GPU)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 210.20 | 5120.25 | 8920.67 | 17196.93 |
| Request Latency (ms) | 210.20 | 5120.25 | 8920.67 | 17196.93 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.718 | 11.374 | 11.030 | 11.359 |
| Output Token Throughput (Tok/s) | 4.72 | 11.37 | 11.03 | 11.36 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 400.88 | 10992.67 | 18212.78 | 36207.49 |
| Request Latency (ms) | 400.88 | 10992.67 | 18212.78 | 36207.49 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.483 | 5.283 | 5.335 | 5.356 |
| Output Token Throughput (Tok/s) | 2.48 | 5.28 | 5.33 | 5.36 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 228.10 | 2989.10 | 5977.81 | 10219.82 |
| Request Latency (ms) | 1068.60 | 7312.48 | 13441.93 | 26352.19 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.934 | 8.730 | 9.443 | 9.381 |
| Output Token Throughput (Tok/s) | 93.39 | 872.84 | 943.94 | 937.88 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 394.61 | 5670.39 | 10115.87 | 30408.06 |
| Request Latency (ms) | 1240.37 | 13634.66 | 26683.18 | 48791.59 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.805 | 4.676 | 4.651 | 4.683 |
| Output Token Throughput (Tok/s) | 80.39 | 467.49 | 464.83 | 468.08 |

### B300 (1 GPU)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 199.26 | 4941.31 | 8459.34 | 16339.70 |
| Request Latency (ms) | 199.26 | 4941.31 | 8459.34 | 16339.70 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.992 | 11.790 | 11.657 | 11.947 |
| Output Token Throughput (Tok/s) | 4.99 | 11.79 | 11.66 | 11.95 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 391.38 | 10135.03 | 16938.30 | 34009.58 |
| Request Latency (ms) | 391.38 | 10135.03 | 16938.30 | 34009.58 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.547 | 5.719 | 5.751 | 5.704 |
| Output Token Throughput (Tok/s) | 2.55 | 5.72 | 5.75 | 5.70 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 185.38 | 2990.42 | 3824.20 | 7851.22 |
| Request Latency (ms) | 976.84 | 6842.78 | 12788.39 | 24383.56 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.022 | 9.329 | 9.931 | 10.370 |
| Output Token Throughput (Tok/s) | 102.22 | 932.67 | 993.01 | 1036.35 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 367.13 | 4848.08 | 7059.35 | 22133.39 |
| Request Latency (ms) | 1168.83 | 12965.80 | 25131.00 | 46044.33 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.852 | 4.916 | 5.026 | 5.244 |
| Output Token Throughput (Tok/s) | 85.12 | 491.56 | 502.13 | 524.20 |

### GB300 (1 GPU)

#### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 208.94 | 5811.38 | 9635.75 | 19617.91 |
| Request Latency (ms) | 208.94 | 5811.38 | 9635.75 | 19617.91 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 4.764 | 9.954 | 10.057 | 9.879 |
| Output Token Throughput (Tok/s) | 4.76 | 9.95 | 10.06 | 9.88 |

#### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 375.96 | 11298.58 | 18844.09 | 38085.09 |
| Request Latency (ms) | 375.96 | 11298.58 | 18844.09 | 38085.09 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.650 | 5.113 | 5.141 | 5.075 |
| Output Token Throughput (Tok/s) | 2.65 | 5.11 | 5.14 | 5.07 |

#### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 205.41 | 3301.25 | 7993.64 | 18471.90 |
| Request Latency (ms) | 971.21 | 6409.05 | 11253.69 | 21708.38 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.028 | 9.539 | 9.656 | 9.491 |
| Output Token Throughput (Tok/s) | 102.77 | 953.45 | 964.95 | 948.87 |

#### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 380.07 | 8112.17 | 16936.69 | 36119.93 |
| Request Latency (ms) | 1165.07 | 12149.11 | 21414.94 | 40118.74 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 0.857 | 4.979 | 4.937 | 5.002 |
| Output Token Throughput (Tok/s) | 85.68 | 497.68 | 492.96 | 500.05 |

## NIM serving

NIM 2.2.0 uses the default preset on one GPU with prefix reuse and the multimodal preprocessor cache disabled. Request Count gives the recorded requests. Only B200, B300 and GB300 have single-GPU FP8 results from both engines. See the [single-token preset comparison](#nim-ttft) for the alternative latency settings.

### NIM default

#### B200 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 121.18 | 3584.83 | 6294.24 | 12447.30 |
| Request Latency (ms) | 121.18 | 3584.83 | 6294.24 | 12447.30 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 8.043 | 16.695 | 16.760 | 16.599 |
| Output Token Throughput (Tok/s) | 8.04 | 16.69 | 16.76 | 16.60 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 250.76 | 6769.23 | 11557.77 | 22828.09 |
| Request Latency (ms) | 250.76 | 6769.23 | 11557.77 | 22828.09 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.919 | 8.719 | 8.876 | 8.833 |
| Output Token Throughput (Tok/s) | 3.92 | 8.72 | 8.88 | 8.83 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 127.83 | 1419.14 | 2965.45 | 5861.84 |
| Request Latency (ms) | 481.96 | 4763.13 | 9204.03 | 18284.49 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.065 | 13.095 | 13.439 | 13.646 |
| Output Token Throughput (Tok/s) | 206.47 | 1309.00 | 1343.12 | 1364.30 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 254.48 | 2703.82 | 6268.75 | 16207.63 |
| Request Latency (ms) | 652.80 | 8477.75 | 16274.45 | 31884.86 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.526 | 7.461 | 7.681 | 7.588 |
| Output Token Throughput (Tok/s) | 152.61 | 745.94 | 768.06 | 758.74 |

#### B300 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 118.05 | 3414.61 | 7393.64 | 15043.71 |
| Request Latency (ms) | 118.05 | 3414.61 | 7393.64 | 15043.71 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 8.378 | 17.431 | 13.246 | 13.070 |
| Output Token Throughput (Tok/s) | 8.38 | 17.43 | 13.25 | 13.07 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 294.28 | 8284.61 | 16238.34 | 31381.01 |
| Request Latency (ms) | 294.28 | 8284.61 | 16238.34 | 31381.01 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 3.352 | 6.775 | 5.930 | 6.437 |
| Output Token Throughput (Tok/s) | 3.35 | 6.77 | 5.93 | 6.44 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 140.89 | 2042.97 | 5616.18 | 9425.28 |
| Request Latency (ms) | 478.97 | 4587.02 | 8951.52 | 17593.75 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.079 | 13.256 | 13.254 | 14.197 |
| Output Token Throughput (Tok/s) | 207.92 | 1325.32 | 1325.05 | 1419.29 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 291.15 | 10816.46 | 16316.47 | 26513.66 |
| Request Latency (ms) | 655.66 | 11602.51 | 17278.88 | 28695.61 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.521 | 5.028 | 5.660 | 6.843 |
| Output Token Throughput (Tok/s) | 152.15 | 502.77 | 565.86 | 683.66 |

#### GB300 (default)

##### Input 50 / Output 1 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 97.27 | 2996.02 | 5147.77 | 10152.17 |
| Request Latency (ms) | 97.27 | 2996.02 | 5147.77 | 10152.17 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 10.112 | 19.946 | 20.298 | 20.307 |
| Output Token Throughput (Tok/s) | 10.11 | 19.95 | 20.30 | 20.31 |

##### Input 50 / Output 1 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 162.32 | 5314.25 | 9174.28 | 18260.93 |
| Request Latency (ms) | 162.32 | 5314.25 | 9174.28 | 18260.93 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 6.066 | 11.101 | 11.042 | 11.027 |
| Output Token Throughput (Tok/s) | 6.07 | 11.10 | 11.04 | 11.03 |

##### Input 50 / Output 100 / Video 1 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 111.19 | 1939.84 | 2730.41 | 5922.14 |
| Request Latency (ms) | 445.39 | 4232.98 | 7570.08 | 15699.88 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 2.238 | 14.836 | 16.414 | 15.765 |
| Output Token Throughput (Tok/s) | 223.79 | 1483.71 | 1640.98 | 1575.88 |

##### Input 50 / Output 100 / Video 2 FPS

| Metric | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|
| Time To First Token (ms) | 171.27 | 2956.36 | 4442.18 | 13398.45 |
| Request Latency (ms) | 544.78 | 6954.40 | 13789.63 | 26354.79 |
| Request Count (requests) | 50 | 320 | 256 | 512 |
| Request Throughput (Req/s) | 1.831 | 9.027 | 9.066 | 9.143 |
| Output Token Throughput (Tok/s) | 183.14 | 902.57 | 906.41 | 914.04 |

### NIM TTFT

For one output token, time to first token equals end-to-end request latency. Each cell shows **default / TTFT preset** in milliseconds at the indicated concurrency. Lower is better. The main results above use the default preset throughout.

| GPU | FPS | Concurrency 1 | Concurrency 64 | Concurrency 128 | Concurrency 256 |
|---|---:|---:|---:|---:|---:|
| B200 | 1 | 121.18 / 128.31 | 3584.83 / 3160.43 | 6294.24 / 5222.69 | 12447.30 / 10580.78 |
| B200 | 2 | 250.76 / 270.95 | 6769.23 / 6164.22 | 11557.77 / 10106.50 | 22828.09 / 21349.31 |
| B300 | 1 | 118.05 / 152.92 | 3414.61 / 2928.57 | 7393.64 / 7741.75 | 15043.71 / 15400.07 |
| B300 | 2 | 294.28 / 334.58 | 8284.61 / 7440.80 | 16238.34 / 16240.02 | 31381.01 / 28278.34 |
| GB300 | 1 | 97.27 / 97.78 | 2996.02 / 2595.48 | 5147.77 / 4670.56 | 10152.17 / 8632.54 |
| GB300 | 2 | 162.32 / 164.99 | 5314.25 / 4639.93 | 9174.28 / 8151.67 | 18260.93 / 16350.68 |
