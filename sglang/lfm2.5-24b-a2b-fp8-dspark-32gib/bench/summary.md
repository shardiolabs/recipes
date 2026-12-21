# LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) vs LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1).

| Series | Model | Measured | Meta |
|---|---|---|---|
| LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | `lfm25-24b-a2b-fp8-dspark-32gib` | 2026-12-21 | engine=sglang-1.0.1, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-FP8, model_revision=f54bf39547fd5b7955abb9fe8d1b151e31fbbddb |
| LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | `lfm25-24b-a2b-fp8-32gib` | 2026-12-21 | engine=sglang-1.0.1, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-FP8, model_revision=f54bf39547fd5b7955abb9fe8d1b151e31fbbddb |

## Context sweep

### Generation (tok/s, higher is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 275 | 115 (-58.3%) |
| 1k | 187 | 113 (-39.4%) |
| 2k | 170 | 116 (-32.2%) |
| 4k | 160 | 114 (-28.9%) |
| 8k | 154 | 111 (-28.1%) |
| 16k | 116 | 109 (-6.5%) |
| 32k | 75.0 | 104 (+38.9%) |
| 48k | 56.3 | 108 (+92.2%) |

### Prompt processing (tok/s, higher is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 4,062 | 3,710 (-8.7%) |
| 1k | 9,344 | 6,361 (-31.9%) |
| 2k | 17,903 | 13,437 (-24.9%) |
| 4k | 25,674 | 23,163 (-9.8%) |
| 8k | 25,148 | 24,537 (-2.4%) |
| 16k | 24,477 | 25,360 (+3.6%) |
| 32k | 19,511 | 22,298 (+14.3%) |
| 48k | 17,899 | 20,253 (+13.2%) |

### Time to first token (s, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 0.128 | 0.134 (+5.1%) |
| 1k | 0.106 | 0.155 (+46.9%) |
| 2k | 0.113 | 0.154 (+36.9%) |
| 4k | 0.158 | 0.176 (+10.8%) |
| 8k | 0.322 | 0.332 (+3.2%) |
| 16k | 0.661 | 0.638 (-3.5%) |
| 32k | 1.65 | 1.45 (-12.4%) |
| 48k | 2.70 | 2.38 (-11.6%) |

### Time per output token (ms, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 3.63 | 8.72 (+140.1%) |
| 1k | 5.36 | 8.85 (+65.1%) |
| 2k | 5.87 | 8.65 (+47.5%) |
| 4k | 6.24 | 8.77 (+40.6%) |
| 8k | 6.49 | 9.02 (+39.0%) |
| 16k | 8.62 | 9.22 (+6.9%) |
| 32k | 13.3 | 9.60 (-28.0%) |
| 48k | 17.8 | 9.24 (-48.0%) |

### Total time (s, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 1.03 | 2.36 (+130.1%) |
| 1k | 1.48 | 2.41 (+63.6%) |
| 2k | 1.60 | 2.34 (+45.9%) |
| 4k | 1.75 | 2.40 (+37.2%) |
| 8k | 1.97 | 2.63 (+33.7%) |
| 16k | 2.85 | 2.99 (+4.9%) |
| 32k | 4.88 | 3.90 (-20.2%) |
| 48k | 7.21 | 4.74 (-34.2%) |

### Peak memory (GiB, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 29.6 | 29.1 (-1.7%) |
| 1k | 29.6 | 29.1 (-1.7%) |
| 2k | 29.6 | 29.1 (-1.7%) |
| 4k | 29.6 | 29.1 (-1.7%) |
| 8k | 29.6 | 29.1 (-1.7%) |
| 16k | 29.6 | 29.1 (-1.7%) |
| 32k | 29.6 | 29.1 (-1.7%) |
| 48k | 29.6 | 29.1 (-1.7%) |

### Output bytes per second (B/s, higher is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 0.5k | 1,498 | 560 (-62.6%) |
| 1k | 948 | 601 (-36.7%) |
| 2k | 846 | 538 (-36.4%) |
| 4k | 710 | 516 (-27.3%) |
| 8k | 698 | 497 (-28.9%) |
| 16k | 568 | 486 (-14.5%) |
| 32k | 322 | 453 (+40.7%) |
| 48k | 264 | 531 (+101.3%) |

## Concurrency

### Aggregate (tok/s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 1 | 133 | 131 (-1.7%) |
| 2 | 205 | 184 (-10.1%) |
| 4 | 366 | 285 (-22.1%) |
| 8 | 583 | 436 (-25.2%) |

### Per stream (tok/s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 1 | 138 | 134 (-3.2%) |
| 2 | 116 | 95.0 (-18.3%) |
| 4 | 99.8 | 73.9 (-26.0%) |
| 8 | 84.7 | 55.4 (-34.6%) |

### TTFT p50 (s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 1 | 0.175 | 0.099 (-43.7%) |
| 2 | 0.179 | 0.162 (-9.3%) |
| 4 | 0.211 | 0.217 (+2.7%) |
| 8 | 0.204 | 0.201 (-1.2%) |

### TTFT p95 (s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 1 | 0.246 | 0.101 (-59.1%) |
| 2 | 0.305 | 0.247 (-19.0%) |
| 4 | 0.241 | 0.483 (+100.7%) |
| 8 | 0.228 | 0.240 (+5.4%) |

### TPOT (ms)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 1 | 7.34 | 7.46 (+1.8%) |
| 2 | 8.61 | 10.5 (+22.2%) |
| 4 | 10.0 | 13.5 (+35.1%) |
| 8 | 11.8 | 18.0 (+52.9%) |

### Peak memory (GiB)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) |
|---|---|---|
| 1 | 29.6 | 29.1 (-1.7%) |
| 2 | 29.6 | 29.1 (-1.7%) |
| 4 | 29.6 | 29.1 (-1.7%) |
| 8 | 29.6 | 29.1 (-1.7%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
