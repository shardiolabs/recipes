# llama.cpp MXFP4 (12 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp MXFP4 (12 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp MXFP4 (12 GiB) | `cascade3-llamacpp-12gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-MXFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 197 |
| 2k | 195 |
| 8k | 192 |
| 16k | 189 |
| 30k | 179 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 1,877 |
| 2k | 2,313 |
| 8k | 2,520 |
| 16k | 2,632 |
| 30k | 2,655 |

### Time to first token (s, lower is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 0.269 |
| 2k | 0.871 |
| 8k | 3.16 |
| 16k | 6.07 |
| 30k | 11.4 |

### Time per output token (ms, lower is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 5.07 |
| 2k | 5.12 |
| 8k | 5.21 |
| 16k | 5.29 |
| 30k | 5.60 |

### Total time (s, lower is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 0.913 |
| 2k | 1.52 |
| 8k | 3.80 |
| 16k | 6.74 |
| 30k | 12.1 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 10.5 |
| 2k | 10.5 |
| 8k | 10.5 |
| 16k | 10.5 |
| 30k | 10.5 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 0.5k | 949 |
| 2k | 921 |
| 8k | 787 |
| 16k | 938 |
| 30k | 875 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 1 | 180 |

### Per stream (tok/s)

| Streams | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 1 | 193 |

### TTFT p50 (s)

| Streams | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 1 | 0.197 |

### TTFT p95 (s)

| Streams | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 1 | 0.262 |

### TPOT (ms)

| Streams | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 1 | 5.18 |

### Peak memory (GiB)

| Streams | llama.cpp MXFP4 (12 GiB) |
|---|---|
| 1 | 10.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
