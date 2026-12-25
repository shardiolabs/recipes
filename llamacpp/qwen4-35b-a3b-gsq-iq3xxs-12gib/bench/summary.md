# Qwen4-35B-A3B GSQ-RCO IQ3_XXS (12GIB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936).

| Series | Model | Measured | Meta |
|---|---|---|---|
| GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) | `qwen4-35b-a3b-gsq-iq3xxs-12gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=5b8788d1 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 86.6 |
| 2k | 90.9 |
| 8k | 87.4 |
| 16k | 92.9 |
| 30k | 85.1 |

### Prompt processing (tok/s, higher is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 800 |
| 2k | 1,304 |
| 8k | 1,907 |
| 16k | 1,630 |
| 30k | 1,651 |

### Time to first token (s, lower is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 0.618 |
| 2k | 1.61 |
| 8k | 4.27 |
| 16k | 9.80 |
| 30k | 18.2 |

### Time per output token (ms, lower is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 11.5 |
| 2k | 11.0 |
| 8k | 11.4 |
| 16k | 10.8 |
| 30k | 11.7 |

### Total time (s, lower is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 2.11 |
| 2k | 2.93 |
| 8k | 5.73 |
| 16k | 11.2 |
| 30k | 19.8 |

### Peak memory (GiB, lower is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 10.6 |
| 2k | 10.6 |
| 8k | 10.6 |
| 16k | 10.6 |
| 30k | 10.6 |

### Output bytes per second (B/s, higher is better)

| Context | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 0.5k | 432 |
| 2k | 456 |
| 8k | 430 |
| 16k | 467 |
| 30k | 426 |

## Concurrency

### Aggregate (tok/s)

| Streams | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 83.1 |

### Per stream (tok/s)

| Streams | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 87.0 |

### TTFT p50 (s)

| Streams | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 0.308 |

### TTFT p95 (s)

| Streams | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 0.484 |

### TPOT (ms)

| Streams | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 11.5 |

### Peak memory (GiB)

| Streams | GSQ-RCO IQ3_XXS 12 GiB (--moe-cache-mib 7936) |
|---|---|
| 1 | 10.6 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
