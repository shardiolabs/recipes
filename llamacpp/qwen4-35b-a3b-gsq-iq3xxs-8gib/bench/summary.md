# Qwen4-35B-A3B GSQ-RCO IQ3_XXS (8GIB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224).

| Series | Model | Measured | Meta |
|---|---|---|---|
| GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) | `qwen4-35b-a3b-gsq-iq3xxs-8gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=5b8788d1 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 86.3 |
| 2k | 85.8 |
| 8k | 84.9 |
| 16k | 78.7 |
| 30k | 81.8 |

### Prompt processing (tok/s, higher is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 746 |
| 2k | 1,029 |
| 8k | 1,214 |
| 16k | 960 |
| 30k | 1,052 |

### Time to first token (s, lower is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 0.682 |
| 2k | 1.98 |
| 8k | 6.61 |
| 16k | 16.9 |
| 30k | 28.7 |

### Time per output token (ms, lower is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 11.6 |
| 2k | 11.7 |
| 8k | 11.8 |
| 16k | 12.7 |
| 30k | 12.2 |

### Total time (s, lower is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 2.19 |
| 2k | 3.48 |
| 8k | 8.13 |
| 16k | 18.5 |
| 30k | 30.2 |

### Peak memory (GiB, lower is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 6.96 |
| 2k | 6.96 |
| 8k | 6.96 |
| 16k | 6.96 |
| 30k | 6.96 |

### Output bytes per second (B/s, higher is better)

| Context | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 0.5k | 420 |
| 2k | 440 |
| 8k | 429 |
| 16k | 377 |
| 30k | 396 |

## Concurrency

### Aggregate (tok/s)

| Streams | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 1 | 72.4 |

### Per stream (tok/s)

| Streams | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 1 | 77.2 |

### TTFT p50 (s)

| Streams | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 1 | 0.431 |

### TTFT p95 (s)

| Streams | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 1 | 0.444 |

### TPOT (ms)

| Streams | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 1 | 13.0 |

### Peak memory (GiB)

| Streams | GSQ-RCO IQ3_XXS 8 GiB (--moe-cache-mib 4224) |
|---|---|
| 1 | 6.96 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
