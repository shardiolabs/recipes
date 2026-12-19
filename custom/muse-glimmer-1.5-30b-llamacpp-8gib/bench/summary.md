# llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | `muse-glimmer-15-30b-llamacpp-8gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 10.4 |
| 2k | 11.4 |
| 8k | 9.84 |
| 16k | 9.74 |
| 30k | 9.31 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 448 |
| 2k | 702 |
| 8k | 849 |
| 16k | 873 |
| 30k | 801 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 1.09 |
| 2k | 2.89 |
| 8k | 9.50 |
| 16k | 18.5 |
| 30k | 37.8 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 95.9 |
| 2k | 87.9 |
| 8k | 102 |
| 16k | 103 |
| 30k | 107 |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 13.3 |
| 2k | 14.1 |
| 8k | 22.4 |
| 16k | 31.5 |
| 30k | 51.5 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 7.27 |
| 2k | 7.27 |
| 8k | 7.51 |
| 16k | 7.27 |
| 30k | 7.27 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 0.5k | 54.3 |
| 2k | 55.5 |
| 8k | 50.2 |
| 16k | 49.1 |
| 30k | 46.5 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 12.3 |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 13.0 |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 1.05 |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 1.11 |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 82.0 |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 15.6% |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) |
|---|---|
| 1 | 7.27 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
