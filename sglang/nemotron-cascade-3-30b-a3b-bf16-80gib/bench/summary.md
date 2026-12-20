# SGLang 1.0.1 BF16 (80+ GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang 1.0.1 BF16 (80+ GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang 1.0.1 BF16 (80+ GiB) | `cascade3-sglang-bf16-80gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 179 |
| 2k | 175 |
| 8k | 165 |
| 16k | 153 |
| 30k | 134 |
| 60k | 107 |
| 110k | 79.8 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 9,331 |
| 2k | 24,620 |
| 8k | 37,357 |
| 16k | 33,984 |
| 30k | 28,689 |
| 60k | 21,048 |
| 110k | 14,615 |

### Time to first token (s, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 0.054 |
| 2k | 0.081 |
| 8k | 0.214 |
| 16k | 0.470 |
| 30k | 1.05 |
| 60k | 2.88 |
| 110k | 7.58 |

### Time per output token (ms, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 5.59 |
| 2k | 5.70 |
| 8k | 6.07 |
| 16k | 6.54 |
| 30k | 7.46 |
| 60k | 9.35 |
| 110k | 12.5 |

### Total time (s, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 0.765 |
| 2k | 0.805 |
| 8k | 0.984 |
| 16k | 1.30 |
| 30k | 2.00 |
| 60k | 4.07 |
| 110k | 9.16 |

### Peak memory (GiB, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 69.9 |
| 2k | 69.9 |
| 8k | 69.9 |
| 16k | 69.9 |
| 30k | 69.9 |
| 60k | 69.9 |
| 110k | 69.9 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 0.5k | 861 |
| 2k | 772 |
| 8k | 731 |
| 16k | 752 |
| 30k | 624 |
| 60k | 435 |
| 110k | 355 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 1 | 178 |
| 2 | 256 |
| 4 | 360 |
| 8 | 489 |

### Per stream (tok/s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 1 | 181 |
| 2 | 130 |
| 4 | 90.9 |
| 8 | 61.7 |

### TTFT p50 (s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 1 | 0.040 |
| 2 | 0.057 |
| 4 | 0.083 |
| 8 | 0.090 |

### TTFT p95 (s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 1 | 0.040 |
| 2 | 0.074 |
| 4 | 0.084 |
| 8 | 0.091 |

### TPOT (ms)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 1 | 5.53 |
| 2 | 7.67 |
| 4 | 11.0 |
| 8 | 16.2 |

### Peak memory (GiB)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) |
|---|---|
| 1 | 69.9 |
| 2 | 69.9 |
| 4 | 69.9 |
| 8 | 69.9 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
