# LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) vs LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560).

| Series | Model | Measured | Meta |
|---|---|---|---|
| LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | `lfm25-24b-a2b-q8_0-32gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |
| LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | `lfm25-24b-a2b-q8_0-dspark-32gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |

## Context sweep

### Generation (tok/s, higher is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 165 | 119 (-27.7%) |
| 1k | 163 | – |
| 2k | 163 | 102 (-37.5%) |
| 4k | 165 | – |
| 8k | 160 | 109 (-31.6%) |
| 16k | 151 | 91.6 (-39.1%) |
| 32k | 139 | 58.1 (-58.1%) |

### Prompt processing (tok/s, higher is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 5,898 | 2,801 (-52.5%) |
| 1k | 5,466 | – |
| 2k | 5,026 | 3,532 (-29.7%) |
| 4k | 6,124 | – |
| 8k | 5,684 | 4,785 (-15.8%) |
| 16k | 5,631 | 4,548 (-19.2%) |
| 32k | 5,203 | 4,331 (-16.8%) |

### Time to first token (s, lower is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 0.085 | 0.183 (+114.7%) |
| 1k | 0.181 | – |
| 2k | 0.402 | 0.578 (+43.9%) |
| 4k | 0.660 | – |
| 8k | 1.43 | 1.69 (+18.0%) |
| 16k | 2.84 | 3.52 (+24.2%) |
| 32k | 6.20 | 7.45 (+20.2%) |

### Time per output token (ms, lower is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 6.06 | 8.39 (+38.3%) |
| 1k | 6.13 | – |
| 2k | 6.13 | 9.80 (+59.9%) |
| 4k | 6.06 | – |
| 8k | 6.27 | 9.16 (+46.2%) |
| 16k | 6.64 | 10.9 (+64.2%) |
| 32k | 7.20 | 17.2 (+138.8%) |

### Total time (s, lower is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 1.63 | 2.30 (+40.9%) |
| 1k | 1.75 | – |
| 2k | 1.97 | 3.03 (+54.3%) |
| 4k | 2.21 | – |
| 8k | 3.01 | 4.05 (+34.7%) |
| 16k | 4.52 | 6.34 (+40.3%) |
| 32k | 8.04 | 11.8 (+47.3%) |

### Peak memory (GiB, lower is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 25.8 | 27.9 (+8.2%) |
| 1k | 25.8 | – |
| 2k | 25.8 | 27.9 (+8.2%) |
| 4k | 25.8 | – |
| 8k | 25.8 | 27.9 (+8.2%) |
| 16k | 25.8 | 27.9 (+8.2%) |
| 32k | 25.8 | 27.9 (+8.2%) |

### Output bytes per second (B/s, higher is better)

| Context | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 0.5k | 783 | 575 (-26.5%) |
| 1k | 862 | – |
| 2k | 793 | 498 (-37.2%) |
| 4k | 791 | – |
| 8k | 730 | 475 (-35.0%) |
| 16k | 636 | 396 (-37.7%) |
| 32k | 628 | 288 (-54.2%) |

## Concurrency

### Aggregate (tok/s)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | 167 | 120 (-27.7%) |
| 2 | 213 | 138 (-35.4%) |
| 4 | 268 | 191 (-28.7%) |

### Per stream (tok/s)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | 169 | 122 (-27.8%) |
| 2 | 109 | 73.2 (-32.6%) |
| 4 | 68.1 | 51.8 (-24.0%) |

### TTFT p50 (s)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | 0.053 | 0.061 (+14.7%) |
| 2 | 0.101 | 0.138 (+37.0%) |
| 4 | 0.148 | 0.208 (+41.0%) |

### TTFT p95 (s)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | 0.063 | 0.063 (+0.5%) |
| 2 | 0.106 | 0.144 (+36.5%) |
| 4 | 0.174 | 0.279 (+59.8%) |

### TPOT (ms)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | 5.91 | 8.24 (+39.4%) |
| 2 | 9.20 | 13.7 (+48.5%) |
| 4 | 14.7 | 19.3 (+31.6%) |

### Draft acceptance (%)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | – | 21.3% |
| 2 | – | 19.9% |
| 4 | – | 22.5% |

### Peak memory (GiB)

| Streams | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) |
|---|---|---|
| 1 | 25.8 | 27.9 (+8.2%) |
| 2 | 25.8 | 27.9 (+8.2%) |
| 4 | 25.8 | 27.9 (+8.2%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
