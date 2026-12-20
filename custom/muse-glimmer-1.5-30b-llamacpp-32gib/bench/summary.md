# llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | `muse-glimmer-15-30b-llamacpp-32gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 184 |
| 2k | 173 |
| 8k | 152 |
| 16k | 155 |
| 30k | 153 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 2,498 |
| 2k | 3,281 |
| 8k | 3,952 |
| 16k | 4,181 |
| 30k | 4,066 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 0.200 |
| 2k | 0.612 |
| 8k | 2.05 |
| 16k | 3.86 |
| 30k | 7.43 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 5.45 |
| 2k | 5.79 |
| 8k | 6.59 |
| 16k | 6.45 |
| 30k | 6.54 |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 0.892 |
| 2k | 1.33 |
| 8k | 2.90 |
| 16k | 4.65 |
| 30k | 8.24 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 24.4 |
| 2k | 24.4 |
| 8k | 24.4 |
| 16k | 24.4 |
| 30k | 24.4 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 0.5k | 893 |
| 2k | 852 |
| 8k | 761 |
| 16k | 740 |
| 30k | 774 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 166 |
| 2 | 272 |
| 4 | 193 |
| 8 | 301 |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 175 |
| 2 | 148 |
| 4 | 53.6 |
| 8 | 46.4 |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 0.150 |
| 2 | 0.179 |
| 4 | 0.267 |
| 8 | 0.298 |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 0.166 |
| 2 | 0.272 |
| 4 | 0.285 |
| 8 | 0.448 |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 5.71 |
| 2 | 6.75 |
| 4 | 18.6 |
| 8 | 21.5 |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 14.6% |
| 2 | 15.9% |
| 4 | 14.9% |
| 8 | 14.8% |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|
| 1 | 24.4 |
| 2 | 24.4 |
| 4 | 24.4 |
| 8 | 24.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
