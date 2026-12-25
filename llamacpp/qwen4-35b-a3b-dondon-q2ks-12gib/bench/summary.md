# Qwen4-35B-A3B dondon Q2_K_S (12GIB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with dondon Q2_K_S 12 GiB (--moe-cache-mib 7936).

| Series | Model | Measured | Meta |
|---|---|---|---|
| dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) | `qwen4-35b-a3b-dondon-q2ks-12gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=c0e7b2d8 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 101 |
| 2k | 99.6 |
| 8k | 98.3 |
| 16k | 97.9 |
| 30k | 97.7 |

### Prompt processing (tok/s, higher is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 1,561 |
| 2k | 2,152 |
| 8k | 2,630 |
| 16k | 2,677 |
| 30k | 2,683 |

### Time to first token (s, lower is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 0.320 |
| 2k | 0.939 |
| 8k | 3.04 |
| 16k | 6.06 |
| 30k | 11.3 |

### Time per output token (ms, lower is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 9.90 |
| 2k | 10.0 |
| 8k | 10.2 |
| 16k | 10.2 |
| 30k | 10.2 |

### Total time (s, lower is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 1.58 |
| 2k | 2.22 |
| 8k | 4.33 |
| 16k | 7.36 |
| 30k | 12.6 |

### Peak memory (GiB, lower is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 10.6 |
| 2k | 10.6 |
| 8k | 10.6 |
| 16k | 10.6 |
| 30k | 10.6 |

### Output bytes per second (B/s, higher is better)

| Context | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 491 |
| 2k | 497 |
| 8k | 486 |
| 16k | 485 |
| 30k | 499 |

## Concurrency

### Aggregate (tok/s)

| Streams | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 98.3 |

### Per stream (tok/s)

| Streams | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 102 |

### TTFT p50 (s)

| Streams | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 0.206 |

### TTFT p95 (s)

| Streams | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 0.225 |

### TPOT (ms)

| Streams | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 9.81 |

### Peak memory (GiB)

| Streams | dondon Q2_K_S 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 10.6 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
