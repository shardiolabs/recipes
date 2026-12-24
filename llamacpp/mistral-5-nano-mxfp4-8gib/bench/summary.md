# Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) | `mistral-5-nano-mxfp4-8gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3070 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 25.6 |
| 2k | 25.3 |
| 8k | 24.8 |
| 16k | 24.2 |
| 30k | 23.6 |

### Prompt processing (tok/s, higher is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 172 |
| 2k | 213 |
| 8k | 220 |
| 16k | 221 |
| 30k | 218 |

### Time to first token (s, lower is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 2.99 |
| 2k | 9.47 |
| 8k | 36.1 |
| 16k | 72.4 |
| 30k | 138 |

### Time per output token (ms, lower is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 39.1 |
| 2k | 39.6 |
| 8k | 40.3 |
| 16k | 41.3 |
| 30k | 42.3 |

### Total time (s, lower is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 7.96 |
| 2k | 14.5 |
| 8k | 41.2 |
| 16k | 77.6 |
| 30k | 143 |

### Peak memory (GiB, lower is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 5.87 |
| 2k | 5.89 |
| 8k | 5.89 |
| 16k | 5.89 |
| 30k | 5.89 |

### Output bytes per second (B/s, higher is better)

| Context | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 0.5k | 130 |
| 2k | 131 |
| 8k | 134 |
| 16k | 132 |
| 30k | 124 |

## Concurrency

### Aggregate (tok/s)

| Streams | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 1 | 23.6 |

### Per stream (tok/s)

| Streams | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 1 | 25.4 |

### TTFT p50 (s)

| Streams | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 1 | 1.65 |

### TTFT p95 (s)

| Streams | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 1 | 1.69 |

### TPOT (ms)

| Streams | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 1 | 39.3 |

### Peak memory (GiB)

| Streams | Mistral-5-Nano MXFP4 8GiB (--cpu-moe 32k) |
|---|---|
| 1 | 5.89 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
