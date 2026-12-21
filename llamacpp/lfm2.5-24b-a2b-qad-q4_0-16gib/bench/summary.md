# LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) vs LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560).

| Series | Model | Measured | Meta |
|---|---|---|---|
| LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | `lfm25-24b-a2b-qad-q4_0-plain-16gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-4090-Laptop-16GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |
| LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) | `lfm25-24b-a2b-qad-q4_0-dspark-16gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-4090-Laptop-16GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |

## Context sweep

### Generation (tok/s, higher is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 183 | 202 (+10.4%) |
| 1k | 178 | 146 (-17.8%) |
| 2k | 180 | 140 (-22.0%) |
| 4k | 179 | 154 (-13.7%) |
| 8k | 172 | 143 (-17.0%) |
| 16k | 164 | 120 (-26.6%) |
| 24k | 155 | 77.4 (-50.0%) |

### Prompt processing (tok/s, higher is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 6,837 | 6,268 (-8.3%) |
| 1k | 7,404 | 6,528 (-11.8%) |
| 2k | 8,051 | 7,135 (-11.4%) |
| 4k | 8,356 | 7,755 (-7.2%) |
| 8k | 8,365 | 7,780 (-7.0%) |
| 16k | 8,045 | 7,334 (-8.8%) |
| 24k | 7,809 | 7,042 (-9.8%) |

### Time to first token (s, lower is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 0.075 | 0.079 (+5.0%) |
| 1k | 0.133 | 0.151 (+13.4%) |
| 2k | 0.253 | 0.283 (+12.0%) |
| 4k | 0.481 | 0.524 (+9.0%) |
| 8k | 0.954 | 1.03 (+7.6%) |
| 16k | 1.98 | 2.18 (+9.7%) |
| 24k | 3.09 | 3.42 (+10.5%) |

### Time per output token (ms, lower is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 5.48 | 4.96 (-9.4%) |
| 1k | 5.62 | 6.84 (+21.7%) |
| 2k | 5.56 | 7.13 (+28.3%) |
| 4k | 5.60 | 6.49 (+15.8%) |
| 8k | 5.81 | 6.99 (+20.4%) |
| 16k | 6.11 | 8.32 (+36.2%) |
| 24k | 6.47 | 12.9 (+99.8%) |

### Total time (s, lower is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 1.47 | 1.34 (-8.8%) |
| 1k | 1.57 | 1.90 (+21.0%) |
| 2k | 1.67 | 2.08 (+25.0%) |
| 4k | 1.91 | 2.18 (+14.1%) |
| 8k | 2.43 | 2.84 (+16.5%) |
| 16k | 3.54 | 4.32 (+22.0%) |
| 24k | 4.73 | 6.71 (+41.9%) |

### Peak memory (GiB, lower is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 13.9 | 15.6 (+11.9%) |
| 1k | 13.9 | 15.6 (+11.9%) |
| 2k | 13.9 | 15.6 (+11.9%) |
| 4k | 13.9 | 15.6 (+11.9%) |
| 8k | 13.9 | 15.6 (+11.9%) |
| 16k | 13.9 | 15.6 (+11.9%) |
| 24k | 13.9 | 15.6 (+11.9%) |

### Output bytes per second (B/s, higher is better)

| Context | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 0.5k | 949 | 1,080 (+13.8%) |
| 1k | 897 | 750 (-16.4%) |
| 2k | 799 | 656 (-18.0%) |
| 4k | 804 | 720 (-10.6%) |
| 8k | 792 | 626 (-20.9%) |
| 16k | 694 | 536 (-22.7%) |
| 24k | 758 | 383 (-49.5%) |

## Concurrency

### Aggregate (tok/s)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | 182 | 137 (-24.9%) |
| 2 | 237 | 163 (-31.1%) |

### Per stream (tok/s)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | 185 | 138 (-25.1%) |
| 2 | 120 | 87.4 (-27.1%) |

### TTFT p50 (s)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | 0.044 | 0.048 (+9.2%) |
| 2 | 0.065 | 0.109 (+68.8%) |

### TTFT p95 (s)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | 0.044 | 0.048 (+9.1%) |
| 2 | 0.074 | 0.120 (+63.1%) |

### TPOT (ms)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | 5.41 | 7.24 (+33.9%) |
| 2 | 8.34 | 11.4 (+37.3%) |

### Draft acceptance (%)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | – | 23.3% |
| 2 | – | 20.8% |

### Peak memory (GiB)

| Streams | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|
| 1 | 13.9 | 15.6 (+11.9%) |
| 2 | 13.9 | 15.6 (+11.9%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
