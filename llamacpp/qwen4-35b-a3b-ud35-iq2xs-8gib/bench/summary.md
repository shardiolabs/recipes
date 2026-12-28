# Qwen4-35B-A3B UD3.5 UD-IQ2_XS (8 GiB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | `qwen4-35b-a3b-ud35-iq2xs-8gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 90.5 |
| 2k | 78.2 |
| 8k | 86.3 |
| 16k | 81.3 |
| 30k | 77.6 |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 860 |
| 2k | 1,077 |
| 8k | 1,376 |
| 16k | 1,423 |
| 30k | 1,310 |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 0.576 |
| 2k | 1.88 |
| 8k | 5.81 |
| 16k | 11.2 |
| 30k | 23.1 |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 11.1 |
| 2k | 12.8 |
| 8k | 11.6 |
| 16k | 12.3 |
| 30k | 12.9 |

### Total time (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 1.98 |
| 2k | 3.50 |
| 8k | 7.28 |
| 16k | 12.7 |
| 30k | 24.6 |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 6.92 |
| 2k | 6.92 |
| 8k | 6.92 |
| 16k | 6.92 |
| 30k | 6.92 |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 446 |
| 2k | 387 |
| 8k | 432 |
| 16k | 390 |
| 30k | 382 |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 75.1 |

### Per stream (tok/s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 79.6 |

### TTFT p50 (s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 0.395 |

### TTFT p95 (s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 0.395 |

### TPOT (ms)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 12.6 |

### Peak memory (GiB)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 6.92 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
