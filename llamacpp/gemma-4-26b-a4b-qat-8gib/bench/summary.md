# Gemma-4-26B-A4B QAT 8GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Gemma-4-26B-A4B QAT 8GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Gemma-4-26B-A4B QAT 8GiB MoE-cache | `gemma4-26b-8gib-moecache` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3070 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 36.4 |
| 2k | 38.5 |
| 8k | 35.6 |
| 16k | 36.4 |
| 30k | 32.3 |

### Prompt processing (tok/s, higher is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 378 |
| 2k | 457 |
| 8k | 543 |
| 16k | 597 |
| 30k | 618 |

### Time to first token (s, lower is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 1.34 |
| 2k | 4.47 |
| 8k | 14.9 |
| 16k | 26.8 |
| 30k | 48.8 |

### Time per output token (ms, lower is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 27.4 |
| 2k | 26.0 |
| 8k | 28.1 |
| 16k | 27.5 |
| 30k | 30.9 |

### Total time (s, lower is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 4.82 |
| 2k | 8.04 |
| 8k | 18.3 |
| 16k | 30.2 |
| 30k | 52.6 |

### Peak memory (GiB, lower is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 6.67 |
| 2k | 6.67 |
| 8k | 6.67 |
| 16k | 6.67 |
| 30k | 6.67 |

### Output bytes per second (B/s, higher is better)

| Context | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 0.5k | 180 |
| 2k | 196 |
| 8k | 191 |
| 16k | 187 |
| 30k | 165 |

## Concurrency

### Aggregate (tok/s)

| Streams | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 1 | 30.0 |

### Per stream (tok/s)

| Streams | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 1 | 32.0 |

### TTFT p50 (s)

| Streams | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 1 | 1.14 |

### TTFT p95 (s)

| Streams | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 1 | 1.25 |

### TPOT (ms)

| Streams | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 1 | 31.3 |

### Peak memory (GiB)

| Streams | Gemma-4-26B-A4B QAT 8GiB MoE-cache |
|---|---|
| 1 | 6.67 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
