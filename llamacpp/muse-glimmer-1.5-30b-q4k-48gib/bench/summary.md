# Muse-Glimmer-1.5-30B Q4_K + Vision + DFlash-2 on llama.cpp (48 GiB GPU, 8×64k F16 KV)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=llamacpp-1.2.0-dev+7e99755, gpu=RTX-PRO-6000-Blackwell-96GB, tier=48gib, quant=Q4_K |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 169 |
| 2k | 159 |
| 8k | 127 |
| 16k | 137 |
| 30k | 144 |
| 60k | 136 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 2,667 |
| 2k | 3,229 |
| 8k | 4,015 |
| 16k | 4,241 |
| 30k | 4,257 |
| 60k | 4,108 |

### Time to first token (s, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 0.186 |
| 2k | 0.622 |
| 8k | 1.99 |
| 16k | 3.79 |
| 30k | 7.10 |
| 60k | 14.7 |

### Time per output token (ms, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 5.91 |
| 2k | 6.30 |
| 8k | 7.88 |
| 16k | 7.30 |
| 30k | 6.94 |
| 60k | 7.38 |

### Total time (s, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 0.933 |
| 2k | 1.38 |
| 8k | 2.98 |
| 16k | 4.71 |
| 30k | 7.97 |
| 60k | 15.8 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 27.8 |
| 2k | 27.8 |
| 8k | 27.8 |
| 16k | 27.8 |
| 30k | 27.8 |
| 60k | 27.8 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 0.5k | 830 |
| 2k | 810 |
| 8k | 673 |
| 16k | 679 |
| 30k | 730 |
| 60k | 681 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 160 |
| 2 | 224 |
| 4 | 187 |
| 8 | 283 |

### Per stream (tok/s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 168 |
| 2 | 124 |
| 4 | 52.3 |
| 8 | 43.6 |

### TTFT p50 (s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 0.144 |
| 2 | 0.189 |
| 4 | 0.289 |
| 8 | 0.243 |

### TTFT p95 (s)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 0.146 |
| 2 | 0.257 |
| 4 | 0.313 |
| 8 | 0.482 |

### TPOT (ms)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 5.96 |
| 2 | 8.09 |
| 4 | 19.1 |
| 8 | 23.0 |

### Draft acceptance (%)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 15.3% |
| 2 | 16.1% |
| 4 | 15.1% |
| 8 | 15.5% |

### Peak memory (GiB)

| Streams | llama.cpp 1.2.0-dev (Q4_K+DF2, 48 GiB, 8x64k) |
|---|---|
| 1 | 27.8 |
| 2 | 27.8 |
| 4 | 27.8 |
| 8 | 27.8 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
