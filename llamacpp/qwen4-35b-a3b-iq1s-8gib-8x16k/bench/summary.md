# Qwen4-35B-A3B UD-IQ1_S on 8 GiB (8x16k, --moe-cache-mib 2560)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) | `qwen4-35b-a3b-8gib-8x16k` | 2026-12-23 | keystone=0.5.7, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=400b9113 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 97.7 |
| 2k | 97.5 |
| 8k | 95.1 |
| 16k | 99.0 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 872 |
| 2k | 1,300 |
| 8k | 1,523 |
| 16k | 1,552 |

### Time to first token (s, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 0.575 |
| 2k | 1.57 |
| 8k | 5.25 |
| 16k | 10.3 |

### Time per output token (ms, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 10.2 |
| 2k | 10.3 |
| 8k | 10.5 |
| 16k | 10.1 |

### Total time (s, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 1.93 |
| 2k | 2.87 |
| 8k | 6.61 |
| 16k | 11.6 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 6.90 |
| 2k | 6.90 |
| 8k | 6.90 |
| 16k | 6.90 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 0.5k | 415 |
| 2k | 474 |
| 8k | 463 |
| 16k | 479 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 1 | 87.6 |
| 2 | 129 |
| 4 | 154 |
| 8 | 159 |

### Per stream (tok/s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 1 | 93.1 |
| 2 | 68.8 |
| 4 | 42.3 |
| 8 | 21.6 |

### TTFT p50 (s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 1 | 0.358 |
| 2 | 0.649 |
| 4 | 1.15 |
| 8 | 2.13 |

### TTFT p95 (s)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 1 | 0.361 |
| 2 | 0.773 |
| 4 | 1.21 |
| 8 | 2.23 |

### TPOT (ms)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 1 | 10.7 |
| 2 | 14.5 |
| 4 | 23.6 |
| 8 | 46.2 |

### Peak memory (GiB)

| Streams | llama.cpp 1.2.0-dev (--moe-cache-mib 2560, 8x16k) |
|---|---|
| 1 | 6.90 |
| 2 | 6.90 |
| 4 | 6.90 |
| 8 | 6.90 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
