# SGLang 1.0.1 NVFP4 (32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang 1.0.1 NVFP4 (32 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang 1.0.1 NVFP4 (32 GiB) | `cascade3-sglang-nvfp4-32gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 254 |
| 2k | 248 |
| 8k | 226 |
| 16k | 203 |
| 30k | 172 |
| 60k | 129 |
| 110k | 92.0 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 16,584 |
| 2k | 39,139 |
| 8k | 52,758 |
| 16k | 46,152 |
| 30k | 36,808 |
| 60k | 25,044 |
| 110k | 16,440 |

### Time to first token (s, lower is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 0.030 |
| 2k | 0.051 |
| 8k | 0.151 |
| 16k | 0.347 |
| 30k | 0.819 |
| 60k | 2.42 |
| 110k | 6.73 |

### Time per output token (ms, lower is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 3.94 |
| 2k | 4.03 |
| 8k | 4.42 |
| 16k | 4.92 |
| 30k | 5.81 |
| 60k | 7.75 |
| 110k | 10.9 |

### Total time (s, lower is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 0.531 |
| 2k | 0.563 |
| 8k | 0.712 |
| 16k | 0.971 |
| 30k | 1.56 |
| 60k | 3.41 |
| 110k | 8.11 |

### Peak memory (GiB, lower is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 28.9 |
| 2k | 28.9 |
| 8k | 28.9 |
| 16k | 28.9 |
| 30k | 28.9 |
| 60k | 28.9 |
| 110k | 28.9 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 1,178 |
| 2k | 951 |
| 8k | 1,007 |
| 16k | 937 |
| 30k | 826 |
| 60k | 604 |
| 110k | 453 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 1 | 256 |
| 2 | 406 |
| 4 | 663 |
| 8 | 1,075 |

### Per stream (tok/s)

| Streams | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 1 | 259 |
| 2 | 207 |
| 4 | 168 |
| 8 | 136 |

### TTFT p50 (s)

| Streams | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 1 | 0.024 |
| 2 | 0.039 |
| 4 | 0.043 |
| 8 | 0.050 |

### TTFT p95 (s)

| Streams | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 1 | 0.024 |
| 2 | 0.047 |
| 4 | 0.044 |
| 8 | 0.051 |

### TPOT (ms)

| Streams | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 1 | 3.86 |
| 2 | 4.84 |
| 4 | 5.96 |
| 8 | 7.36 |

### Peak memory (GiB)

| Streams | SGLang 1.0.1 NVFP4 (32 GiB) |
|---|---|
| 1 | 28.9 |
| 2 | 28.9 |
| 4 | 28.9 |
| 8 | 28.9 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
