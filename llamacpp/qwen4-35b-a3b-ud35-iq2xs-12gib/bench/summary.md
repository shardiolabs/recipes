# Qwen4-35B-A3B UD3.5 UD-IQ2_XS (12 GiB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | `qwen4-35b-a3b-ud35-iq2xs-12gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 91.7 |
| 2k | 89.8 |
| 8k | 86.7 |
| 16k | 81.2 |
| 30k | 80.8 |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 1,407 |
| 2k | 1,995 |
| 8k | 2,307 |
| 16k | 2,245 |
| 30k | 2,275 |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 0.352 |
| 2k | 1.05 |
| 8k | 3.47 |
| 16k | 7.12 |
| 30k | 13.2 |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 10.9 |
| 2k | 11.1 |
| 8k | 11.5 |
| 16k | 12.3 |
| 30k | 12.4 |

### Total time (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 1.74 |
| 2k | 2.46 |
| 8k | 5.08 |
| 16k | 8.83 |
| 30k | 14.7 |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 10.5 |
| 2k | 10.5 |
| 8k | 10.5 |
| 16k | 10.5 |
| 30k | 10.5 |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 0.5k | 454 |
| 2k | 430 |
| 8k | 402 |
| 16k | 388 |
| 30k | 398 |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 1 | 88.7 |

### Per stream (tok/s)

| Streams | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 1 | 92.6 |

### TTFT p50 (s)

| Streams | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 1 | 0.233 |

### TTFT p95 (s)

| Streams | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 1 | 0.249 |

### TPOT (ms)

| Streams | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 1 | 10.8 |

### Peak memory (GiB)

| Streams | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) |
|---|---|
| 1 | 10.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
