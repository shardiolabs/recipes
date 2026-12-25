# Qwen4-35B-A3B dondon Q2_K_S (8GIB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with dondon Q2_K_S 8 GiB (--moe-cache-mib 4096).

| Series | Model | Measured | Meta |
|---|---|---|---|
| dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) | `qwen4-35b-a3b-dondon-q2ks-8gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=c0e7b2d8 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 93.8 |
| 2k | 92.7 |
| 8k | 92.2 |
| 16k | 93.3 |
| 30k | 91.9 |

### Prompt processing (tok/s, higher is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 978 |
| 2k | 1,300 |
| 8k | 1,513 |
| 16k | 1,491 |
| 30k | 1,477 |

### Time to first token (s, lower is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 0.524 |
| 2k | 1.55 |
| 8k | 5.27 |
| 16k | 10.7 |
| 30k | 20.5 |

### Time per output token (ms, lower is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 10.7 |
| 2k | 10.8 |
| 8k | 10.8 |
| 16k | 10.7 |
| 30k | 10.9 |

### Total time (s, lower is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 1.88 |
| 2k | 2.92 |
| 8k | 6.66 |
| 16k | 12.1 |
| 30k | 21.8 |

### Peak memory (GiB, lower is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 6.90 |
| 2k | 6.90 |
| 8k | 6.90 |
| 16k | 6.90 |
| 30k | 6.90 |

### Output bytes per second (B/s, higher is better)

| Context | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 0.5k | 457 |
| 2k | 463 |
| 8k | 449 |
| 16k | 462 |
| 30k | 477 |

## Concurrency

### Aggregate (tok/s)

| Streams | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 81.2 |

### Per stream (tok/s)

| Streams | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 86.3 |

### TTFT p50 (s)

| Streams | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 0.351 |

### TTFT p95 (s)

| Streams | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 0.379 |

### TPOT (ms)

| Streams | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 11.6 |

### Peak memory (GiB)

| Streams | dondon Q2_K_S 8 GiB (--moe-cache-mib 4096) |
|---|---|
| 1 | 6.90 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
