# llama.cpp MXFP4 (8 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp MXFP4 (8 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp MXFP4 (8 GiB) | `cascade3-llamacpp-8gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-MXFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 152 |
| 2k | 148 |
| 8k | 146 |
| 16k | 140 |
| 30k | 135 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 1,301 |
| 2k | 1,610 |
| 8k | 1,375 |
| 16k | 1,781 |
| 30k | 1,781 |

### Time to first token (s, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 0.388 |
| 2k | 1.25 |
| 8k | 5.80 |
| 16k | 8.99 |
| 30k | 16.9 |

### Time per output token (ms, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 6.59 |
| 2k | 6.75 |
| 8k | 6.86 |
| 16k | 7.13 |
| 30k | 7.40 |

### Total time (s, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 1.23 |
| 2k | 2.12 |
| 8k | 6.65 |
| 16k | 9.97 |
| 30k | 17.9 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 6.10 |
| 2k | 6.10 |
| 8k | 6.10 |
| 16k | 6.10 |
| 30k | 6.10 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 0.5k | 721 |
| 2k | 715 |
| 8k | 581 |
| 16k | 686 |
| 30k | 640 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 1 | 129 |

### Per stream (tok/s)

| Streams | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 1 | 142 |

### TTFT p50 (s)

| Streams | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 1 | 0.365 |

### TTFT p95 (s)

| Streams | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 1 | 0.367 |

### TPOT (ms)

| Streams | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 1 | 7.04 |

### Peak memory (GiB)

| Streams | llama.cpp MXFP4 (8 GiB) |
|---|---|
| 1 | 6.10 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
