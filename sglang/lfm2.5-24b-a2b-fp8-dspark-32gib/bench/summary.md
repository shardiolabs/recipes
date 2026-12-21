# LFM2.5-24B-A2B FP8 on SGLang (32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang FP8 plain.

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang FP8 plain | `lfm25-24b-a2b-fp8-32gib` | 2026-12-21 | engine=sglang-1.0.1, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-FP8, model_revision=f54bf39547fd5b7955abb9fe8d1b151e31fbbddb |
| SGLang FP8 + DSpark-9 | `lfm25-24b-a2b-fp8-dspark-32gib` | 2026-12-21 | engine=sglang-1.0.1, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-FP8, model_revision=f54bf39547fd5b7955abb9fe8d1b151e31fbbddb |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 115 | 275 (+140.1%) |
| 1k | 113 | 187 (+65.1%) |
| 2k | 116 | 170 (+47.5%) |
| 4k | 114 | 160 (+40.6%) |
| 8k | 111 | 154 (+39.0%) |
| 16k | 109 | 116 (+6.9%) |
| 32k | 104 | 75.0 (-28.0%) |
| 48k | 108 | 56.3 (-48.0%) |

### Prompt processing (tok/s, higher is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 3,710 | 4,062 (+9.5%) |
| 1k | 6,361 | 9,344 (+46.9%) |
| 2k | 13,437 | 17,903 (+33.2%) |
| 4k | 23,163 | 25,674 (+10.8%) |
| 8k | 24,537 | 25,148 (+2.5%) |
| 16k | 25,360 | 24,477 (-3.5%) |
| 32k | 22,298 | 19,511 (-12.5%) |
| 48k | 20,253 | 17,899 (-11.6%) |

### Time to first token (s, lower is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 0.134 | 0.128 (-4.8%) |
| 1k | 0.155 | 0.106 (-31.9%) |
| 2k | 0.154 | 0.113 (-27.0%) |
| 4k | 0.176 | 0.158 (-9.8%) |
| 8k | 0.332 | 0.322 (-3.1%) |
| 16k | 0.638 | 0.661 (+3.7%) |
| 32k | 1.45 | 1.65 (+14.2%) |
| 48k | 2.38 | 2.70 (+13.2%) |

### Time per output token (ms, lower is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 8.72 | 3.63 (-58.3%) |
| 1k | 8.85 | 5.36 (-39.4%) |
| 2k | 8.65 | 5.87 (-32.2%) |
| 4k | 8.77 | 6.24 (-28.9%) |
| 8k | 9.02 | 6.49 (-28.1%) |
| 16k | 9.22 | 8.62 (-6.5%) |
| 32k | 9.60 | 13.3 (+38.9%) |
| 48k | 9.24 | 17.8 (+92.2%) |

### Total time (s, lower is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 2.36 | 1.03 (-56.5%) |
| 1k | 2.41 | 1.48 (-38.9%) |
| 2k | 2.34 | 1.60 (-31.5%) |
| 4k | 2.40 | 1.75 (-27.1%) |
| 8k | 2.63 | 1.97 (-25.2%) |
| 16k | 2.99 | 2.85 (-4.7%) |
| 32k | 3.90 | 4.88 (+25.3%) |
| 48k | 4.74 | 7.21 (+52.0%) |

### Peak memory (GiB, lower is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 29.1 | 29.6 (+1.8%) |
| 1k | 29.1 | 29.6 (+1.8%) |
| 2k | 29.1 | 29.6 (+1.8%) |
| 4k | 29.1 | 29.6 (+1.8%) |
| 8k | 29.1 | 29.6 (+1.8%) |
| 16k | 29.1 | 29.6 (+1.8%) |
| 32k | 29.1 | 29.6 (+1.8%) |
| 48k | 29.1 | 29.6 (+1.8%) |

### Output bytes per second (B/s, higher is better)

| Context | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 0.5k | 560 | 1,498 (+167.2%) |
| 1k | 601 | 948 (+57.9%) |
| 2k | 538 | 846 (+57.2%) |
| 4k | 516 | 710 (+37.6%) |
| 8k | 497 | 698 (+40.6%) |
| 16k | 486 | 568 (+16.9%) |
| 32k | 453 | 322 (-28.9%) |
| 48k | 531 | 264 (-50.3%) |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 1 | 131 | 133 (+1.8%) |
| 2 | 184 | 205 (+11.3%) |
| 4 | 285 | 366 (+28.3%) |
| 8 | 436 | 583 (+33.7%) |

### Per stream (tok/s)

| Streams | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 1 | 134 | 138 (+3.3%) |
| 2 | 95.0 | 116 (+22.5%) |
| 4 | 73.9 | 99.8 (+35.1%) |
| 8 | 55.4 | 84.7 (+52.9%) |

### TTFT p50 (s)

| Streams | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 1 | 0.099 | 0.175 (+77.5%) |
| 2 | 0.162 | 0.179 (+10.2%) |
| 4 | 0.217 | 0.211 (-2.6%) |
| 8 | 0.201 | 0.204 (+1.2%) |

### TTFT p95 (s)

| Streams | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 1 | 0.101 | 0.246 (+144.5%) |
| 2 | 0.247 | 0.305 (+23.5%) |
| 4 | 0.483 | 0.241 (-50.2%) |
| 8 | 0.240 | 0.228 (-5.1%) |

### TPOT (ms)

| Streams | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 1 | 7.46 | 7.34 (-1.7%) |
| 2 | 10.5 | 8.61 (-18.2%) |
| 4 | 13.5 | 10.0 (-26.0%) |
| 8 | 18.0 | 11.8 (-34.6%) |

### Peak memory (GiB)

| Streams | SGLang FP8 plain | SGLang FP8 + DSpark-9 |
|---|---|---|
| 1 | 29.1 | 29.6 (+1.8%) |
| 2 | 29.1 | 29.6 (+1.8%) |
| 4 | 29.1 | 29.6 (+1.8%) |
| 8 | 29.1 | 29.6 (+1.8%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
