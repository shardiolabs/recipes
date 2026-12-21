# Muse-Glimmer-1.5-30B Q4_K + Vision + DFlash-2 on llama.cpp (48–80+ GiB GPU, 8×128k / 1M F16 KV)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=llamacpp-1.2.0-dev+7e99755, gpu=RTX-PRO-6000-Blackwell-96GB, tier=80gib, quant=Q4_K |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 169 |
| 2k | 159 |
| 8k | 126 |
| 16k | 137 |
| 30k | 144 |
| 60k | 135 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 2,631 |
| 2k | 3,169 |
| 8k | 4,022 |
| 16k | 4,267 |
| 30k | 4,279 |
| 60k | 4,114 |

### Time to first token (s, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 0.189 |
| 2k | 0.639 |
| 8k | 1.98 |
| 16k | 3.77 |
| 30k | 7.06 |
| 60k | 14.7 |

### Time per output token (ms, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 5.92 |
| 2k | 6.29 |
| 8k | 7.93 |
| 16k | 7.30 |
| 30k | 6.95 |
| 60k | 7.40 |

### Total time (s, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 0.937 |
| 2k | 1.39 |
| 8k | 2.99 |
| 16k | 4.69 |
| 30k | 7.95 |
| 60k | 15.9 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 34.3 |
| 2k | 34.3 |
| 8k | 34.3 |
| 16k | 34.3 |
| 30k | 34.3 |
| 60k | 34.3 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 0.5k | 828 |
| 2k | 811 |
| 8k | 670 |
| 16k | 679 |
| 30k | 728 |
| 60k | 679 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 160 |
| 2 | 222 |
| 4 | 176 |
| 8 | 252 |

### Per stream (tok/s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 168 |
| 2 | 124 |
| 4 | 50.3 |
| 8 | 40.8 |

### TTFT p50 (s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 0.154 |
| 2 | 0.202 |
| 4 | 0.331 |
| 8 | 0.264 |

### TTFT p95 (s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 0.210 |
| 2 | 0.274 |
| 4 | 0.349 |
| 8 | 0.435 |

### TPOT (ms)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 5.97 |
| 2 | 8.10 |
| 4 | 19.9 |
| 8 | 24.5 |

### Draft acceptance (%)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 15.3% |
| 2 | 16.1% |
| 4 | 15.1% |
| 8 | 15.3% |

### Peak memory (GiB)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 80 GiB, 8x128k) |
|---|---|
| 1 | 34.3 |
| 2 | 34.3 |
| 4 | 34.3 |
| 8 | 34.3 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
