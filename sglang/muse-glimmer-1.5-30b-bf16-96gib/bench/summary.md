# Muse-Glimmer-1.5-30B BF16 + Vision + DFlash-2 on SGLang (96 GiB GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang fe4a794a (BF16+DF2, 96 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang fe4a794a (BF16+DF2, 96 GiB) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=sglang-fe4a794a, gpu=RTX-PRO-6000-Blackwell-96GB, tier=96gib, quant=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 71.8 |
| 2k | 63.1 |
| 8k | 62.6 |
| 16k | 58.5 |
| 30k | 55.9 |
| 60k | 60.6 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 3,248 |
| 2k | 5,734 |
| 8k | 6,644 |
| 16k | 6,654 |
| 30k | 6,545 |
| 60k | 6,155 |

### Time to first token (s, lower is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 0.153 |
| 2k | 0.359 |
| 8k | 1.20 |
| 16k | 2.42 |
| 30k | 4.61 |
| 60k | 9.86 |

### Time per output token (ms, lower is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 13.9 |
| 2k | 15.9 |
| 8k | 16.0 |
| 16k | 17.1 |
| 30k | 17.9 |
| 60k | 16.5 |

### Total time (s, lower is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 1.82 |
| 2k | 2.28 |
| 8k | 3.43 |
| 16k | 4.56 |
| 30k | 6.87 |
| 60k | 11.9 |

### Peak memory (GiB, lower is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 87.1 |
| 2k | 87.1 |
| 8k | 88.8 |
| 16k | 90.0 |
| 30k | 90.0 |
| 60k | 90.0 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 0.5k | 386 |
| 2k | 339 |
| 8k | 335 |
| 16k | 298 |
| 30k | 301 |
| 60k | 309 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 1 | 69.1 |
| 2 | 132 |
| 4 | 204 |
| 8 | 358 |

### Per stream (tok/s)

| Streams | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 1 | 69.7 |
| 2 | 70.3 |
| 4 | 68.3 |
| 8 | 65.3 |

### TTFT p50 (s)

| Streams | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 1 | 0.133 |
| 2 | 0.139 |
| 4 | 0.137 |
| 8 | 0.141 |

### TTFT p95 (s)

| Streams | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 1 | 0.134 |
| 2 | 0.293 |
| 4 | 0.146 |
| 8 | 0.178 |

### TPOT (ms)

| Streams | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 1 | 14.4 |
| 2 | 14.3 |
| 4 | 14.6 |
| 8 | 15.3 |

### Peak memory (GiB)

| Streams | SGLang fe4a794a (BF16+DF2, 96 GiB) |
|---|---|
| 1 | 90.0 |
| 2 | 90.0 |
| 4 | 90.0 |
| 8 | 90.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
