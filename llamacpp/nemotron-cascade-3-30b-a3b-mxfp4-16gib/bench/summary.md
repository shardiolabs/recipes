# llama.cpp MXFP4 (16 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp MXFP4 (16 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp MXFP4 (16 GiB) | `cascade3-llamacpp-16gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-MXFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 282 |
| 2k | 277 |
| 8k | 270 |
| 16k | 265 |
| 30k | 238 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 3,206 |
| 2k | 4,064 |
| 8k | 4,361 |
| 16k | 4,532 |
| 30k | 4,574 |

### Time to first token (s, lower is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 0.152 |
| 2k | 0.496 |
| 8k | 1.84 |
| 16k | 3.52 |
| 30k | 6.59 |

### Time per output token (ms, lower is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 3.54 |
| 2k | 3.61 |
| 8k | 3.71 |
| 16k | 3.78 |
| 30k | 4.19 |

### Total time (s, lower is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 0.611 |
| 2k | 0.953 |
| 8k | 2.32 |
| 16k | 4.00 |
| 30k | 7.11 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 14.3 |
| 2k | 14.3 |
| 8k | 14.3 |
| 16k | 14.3 |
| 30k | 14.3 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 0.5k | 1,352 |
| 2k | 1,142 |
| 8k | 1,054 |
| 16k | 1,412 |
| 30k | 1,129 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 1 | 258 |

### Per stream (tok/s)

| Streams | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 1 | 275 |

### TTFT p50 (s)

| Streams | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 1 | 0.123 |

### TTFT p95 (s)

| Streams | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 1 | 0.138 |

### TPOT (ms)

| Streams | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 1 | 3.64 |

### Peak memory (GiB)

| Streams | llama.cpp MXFP4 (16 GiB) |
|---|---|
| 1 | 14.3 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
