# SGLang 1.0.1 FP8 (48 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang 1.0.1 FP8 (48 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang 1.0.1 FP8 (48 GiB) | `cascade3-sglang-fp8-48gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FP8 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 231 |
| 2k | 225 |
| 8k | 207 |
| 16k | 189 |
| 30k | 161 |
| 60k | 123 |
| 110k | 88.9 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 13,619 |
| 2k | 33,091 |
| 8k | 45,656 |
| 16k | 40,526 |
| 30k | 33,384 |
| 60k | 23,404 |
| 110k | 15,689 |

### Time to first token (s, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 0.036 |
| 2k | 0.061 |
| 8k | 0.175 |
| 16k | 0.394 |
| 30k | 0.903 |
| 60k | 2.59 |
| 110k | 7.06 |

### Time per output token (ms, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 4.32 |
| 2k | 4.45 |
| 8k | 4.83 |
| 16k | 5.30 |
| 30k | 6.21 |
| 60k | 8.11 |
| 110k | 11.2 |

### Total time (s, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 0.586 |
| 2k | 0.626 |
| 8k | 0.789 |
| 16k | 1.07 |
| 30k | 1.69 |
| 60k | 3.62 |
| 110k | 8.49 |

### Peak memory (GiB, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 41.4 |
| 2k | 41.4 |
| 8k | 41.4 |
| 16k | 41.4 |
| 30k | 41.4 |
| 60k | 41.4 |
| 110k | 41.4 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 0.5k | 1,072 |
| 2k | 1,066 |
| 8k | 957 |
| 16k | 907 |
| 30k | 754 |
| 60k | 561 |
| 110k | 447 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 1 | 231 |
| 2 | 346 |
| 4 | 527 |
| 8 | 796 |

### Per stream (tok/s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 1 | 233 |
| 2 | 175 |
| 4 | 133 |
| 8 | 100 |

### TTFT p50 (s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 1 | 0.027 |
| 2 | 0.043 |
| 4 | 0.053 |
| 8 | 0.059 |

### TTFT p95 (s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 1 | 0.029 |
| 2 | 0.046 |
| 4 | 0.054 |
| 8 | 0.060 |

### TPOT (ms)

| Streams | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 1 | 4.29 |
| 2 | 5.70 |
| 4 | 7.50 |
| 8 | 9.95 |

### Peak memory (GiB)

| Streams | SGLang 1.0.1 FP8 (48 GiB) |
|---|---|
| 1 | 41.4 |
| 2 | 41.4 |
| 4 | 41.4 |
| 8 | 41.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
