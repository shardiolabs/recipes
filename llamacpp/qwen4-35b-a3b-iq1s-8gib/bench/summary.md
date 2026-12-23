# Qwen4-35B-A3B UD-IQ1_S on 8 GiB (1x32k, --moe-cache-mib 4608)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp 1.2.0-dev (--moe-cache-mib 4608).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp 1.2.0-dev (--moe-cache-mib 4608) | `qwen4-35b-a3b-8gib` | 2026-12-23 | keystone=0.5.7, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=400b9113 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 103 |
| 2k | 102 |
| 8k | 102 |
| 16k | 105 |
| 30k | 104 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 1,231 |
| 2k | 1,688 |
| 8k | 2,071 |
| 16k | 2,112 |
| 30k | 2,126 |

### Time to first token (s, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 0.420 |
| 2k | 1.21 |
| 8k | 3.93 |
| 16k | 7.58 |
| 30k | 14.2 |

### Time per output token (ms, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 9.73 |
| 2k | 9.77 |
| 8k | 9.77 |
| 16k | 9.51 |
| 30k | 9.62 |

### Total time (s, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 1.63 |
| 2k | 2.44 |
| 8k | 5.15 |
| 16k | 8.81 |
| 30k | 15.4 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 6.99 |
| 2k | 6.99 |
| 8k | 6.99 |
| 16k | 6.99 |
| 30k | 6.99 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 0.5k | 454 |
| 2k | 495 |
| 8k | 492 |
| 16k | 536 |
| 30k | 496 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 1 | 97.8 |

### Per stream (tok/s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 1 | 103 |

### TTFT p50 (s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 1 | 0.261 |

### TTFT p95 (s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 1 | 0.272 |

### TPOT (ms)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 1 | 9.71 |

### Peak memory (GiB)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 4608) |
|---|---|
| 1 | 6.99 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
