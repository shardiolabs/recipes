# Muse-Glimmer-1.5-30B BF16 on TensorFold (80–96 GiB GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with TensorFold PR#10942 (BF16 plain, C1-C8, 65k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| TensorFold PR#10942 (BF16 plain, C1-C8, 65k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=tensorfold-1.4.7+pr10942, gpu=RTX-PRO-6000-Blackwell-96GB, tier=96gib, quant=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 24.8 |
| 2k | 23.8 |
| 8k | 23.1 |
| 16k | 22.4 |
| 30k | 21.1 |
| 60k | 18.0 |

### Prompt processing (tok/s, higher is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 1,975 |
| 2k | 3,750 |
| 8k | 4,628 |
| 16k | 4,388 |
| 30k | 3,988 |
| 60k | 3,292 |

### Time to first token (s, lower is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 0.247 |
| 2k | 0.545 |
| 8k | 1.72 |
| 16k | 3.66 |
| 30k | 7.58 |
| 60k | 18.5 |

### Time per output token (ms, lower is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 40.3 |
| 2k | 42.1 |
| 8k | 43.2 |
| 16k | 44.7 |
| 30k | 47.5 |
| 60k | 55.6 |

### Total time (s, lower is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 5.32 |
| 2k | 5.85 |
| 8k | 7.17 |
| 16k | 9.30 |
| 30k | 13.6 |
| 60k | 25.5 |

### Peak memory (GiB, lower is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 60.4 |
| 2k | 60.4 |
| 8k | 60.4 |
| 16k | 60.4 |
| 30k | 60.4 |
| 60k | 60.9 |

### Output bytes per second (B/s, higher is better)

| Context | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 0.5k | 134 |
| 2k | 122 |
| 8k | 120 |
| 16k | 116 |
| 30k | 105 |
| 60k | 90.7 |

## Concurrency

### Aggregate (tok/s)

| Streams | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 1 | 24.6 |
| 2 | 47.2 |
| 4 | 88.4 |
| 8 | 157 |

### Per stream (tok/s)

| Streams | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 1 | 24.8 |
| 2 | 23.8 |
| 4 | 22.4 |
| 8 | 19.9 |

### TTFT p50 (s)

| Streams | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 1 | 0.216 |
| 2 | 0.217 |
| 4 | 0.312 |
| 8 | 0.508 |

### TTFT p95 (s)

| Streams | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 1 | 0.217 |
| 2 | 0.313 |
| 4 | 0.316 |
| 8 | 0.512 |

### TPOT (ms)

| Streams | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 1 | 40.4 |
| 2 | 42.0 |
| 4 | 44.7 |
| 8 | 50.2 |

### Peak memory (GiB)

| Streams | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|
| 1 | 60.4 |
| 2 | 60.4 |
| 4 | 60.4 |
| 8 | 60.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
