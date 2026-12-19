# llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | `muse-glimmer-15-30b-llamacpp-12gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 15.5 |
| 2k | 14.9 |
| 8k | 13.2 |
| 16k | 13.6 |
| 30k | 14.4 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 573 |
| 2k | 873 |
| 8k | 1,037 |
| 16k | 1,083 |
| 30k | 1,094 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 0.856 |
| 2k | 2.32 |
| 8k | 7.78 |
| 16k | 14.9 |
| 30k | 27.6 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 64.7 |
| 2k | 67.6 |
| 8k | 75.9 |
| 16k | 73.7 |
| 30k | 69.7 |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 9.07 |
| 2k | 10.9 |
| 8k | 17.4 |
| 16k | 24.3 |
| 30k | 36.5 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 11.0 |
| 2k | 11.0 |
| 8k | 11.0 |
| 16k | 11.0 |
| 30k | 11.3 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 0.5k | 80.8 |
| 2k | 74.5 |
| 8k | 65.9 |
| 16k | 67.0 |
| 30k | 71.4 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 19.9 |
| 2 | 15.4 |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 21.1 |
| 2 | 8.23 |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 0.766 |
| 2 | 1.21 |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 0.768 |
| 2 | 1.44 |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 50.5 |
| 2 | 122 |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 19.1% |
| 2 | 12.9% |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) |
|---|---|
| 1 | 11.0 |
| 2 | 11.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
