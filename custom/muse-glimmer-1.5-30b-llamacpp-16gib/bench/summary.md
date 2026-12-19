# llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | `muse-glimmer-15-30b-llamacpp-16gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 35.2 |
| 2k | 29.6 |
| 8k | 28.6 |
| 16k | 27.4 |
| 30k | 28.2 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 1,018 |
| 2k | 1,513 |
| 8k | 1,803 |
| 16k | 1,853 |
| 30k | 1,881 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 0.482 |
| 2k | 1.34 |
| 8k | 4.47 |
| 16k | 8.71 |
| 30k | 16.1 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 28.5 |
| 2k | 34.6 |
| 8k | 35.2 |
| 16k | 36.8 |
| 30k | 35.6 |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 4.10 |
| 2k | 5.73 |
| 8k | 8.94 |
| 16k | 13.4 |
| 30k | 20.6 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 14.2 |
| 2k | 14.2 |
| 8k | 14.2 |
| 16k | 14.2 |
| 30k | 14.2 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 0.5k | 183 |
| 2k | 146 |
| 8k | 143 |
| 16k | 137 |
| 30k | 138 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 35.9 |
| 2 | 35.3 |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 38.0 |
| 2 | 18.5 |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 0.405 |
| 2 | 0.592 |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 0.406 |
| 2 | 0.656 |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 27.2 |
| 2 | 54.0 |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 16.2% |
| 2 | 14.3% |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) |
|---|---|
| 1 | 14.2 |
| 2 | 14.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
