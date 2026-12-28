# Qwen4-35B-A3B UD3.5 UD-Q4_K_XL Vision (32 GiB fit, GB10)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) | `qwen4-35b-a3b-ud35-q4kxl-32gib-vision` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (32 GiB discrete fit), model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 55.2 |
| 2k | 54.2 |
| 8k | 54.1 |
| 16k | 53.0 |
| 30k | 53.8 |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 1,749 |
| 2k | 2,194 |
| 8k | 2,446 |
| 16k | 2,443 |
| 30k | 2,415 |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 0.289 |
| 2k | 0.924 |
| 8k | 3.27 |
| 16k | 6.55 |
| 30k | 12.5 |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 18.1 |
| 2k | 18.4 |
| 8k | 18.5 |
| 16k | 18.9 |
| 30k | 18.6 |

### Total time (s, lower is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 2.59 |
| 2k | 3.27 |
| 8k | 5.64 |
| 16k | 8.95 |
| 30k | 14.9 |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 32.1 |
| 2k | 32.2 |
| 8k | 32.2 |
| 16k | 32.3 |
| 30k | 32.2 |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 0.5k | 270 |
| 2k | 259 |
| 8k | 258 |
| 16k | 253 |
| 30k | 258 |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 1 | 55.8 |

### Per stream (tok/s)

| Streams | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 1 | 56.5 |

### TTFT p50 (s)

| Streams | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 1 | 0.134 |

### TTFT p95 (s)

| Streams | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 1 | 0.139 |

### TPOT (ms)

| Streams | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 1 | 17.7 |

### Peak memory (GiB)

| Streams | UD3.5 UD-Q4_K_XL 32 GiB Vision (1x131k, GB10) |
|---|---|
| 1 | 32.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
