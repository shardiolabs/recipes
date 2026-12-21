# SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | `muse-glimmer-15-30b-sglang-24gib` | 2026-12-19 | keystone=0.5.0-direct, engine=sglang-pr59492, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 170 |
| 2k | 176 |
| 8k | 156 |
| 16k | 129 |
| 30k | 150 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 3,784 |
| 2k | 4,174 |
| 8k | 4,052 |
| 16k | 3,931 |
| 30k | 3,810 |

### Time to first token (s, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 0.129 |
| 2k | 0.490 |
| 8k | 1.97 |
| 16k | 4.07 |
| 30k | 7.93 |

### Time per output token (ms, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 5.90 |
| 2k | 5.69 |
| 8k | 6.42 |
| 16k | 7.74 |
| 30k | 6.66 |

### Total time (s, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 0.873 |
| 2k | 1.22 |
| 8k | 2.79 |
| 16k | 5.05 |
| 30k | 8.78 |

### Peak memory (GiB, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 23.4 |
| 2k | 23.4 |
| 8k | 23.4 |
| 16k | 23.4 |
| 30k | 23.4 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 0.5k | 877 |
| 2k | 879 |
| 8k | 784 |
| 16k | 696 |
| 30k | 760 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 1 | 176 |
| 2 | 302 |
| 4 | 393 |

### Per stream (tok/s)

| Streams | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 1 | 179 |
| 2 | 157 |
| 4 | 118 |

### TTFT p50 (s)

| Streams | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 1 | 0.058 |
| 2 | 0.056 |
| 4 | 0.083 |

### TTFT p95 (s)

| Streams | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 1 | 0.058 |
| 2 | 0.080 |
| 4 | 0.083 |

### TPOT (ms)

| Streams | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 1 | 5.59 |
| 2 | 6.36 |
| 4 | 8.52 |

### Peak memory (GiB)

| Streams | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) |
|---|---|
| 1 | 23.4 |
| 2 | 23.4 |
| 4 | 23.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
