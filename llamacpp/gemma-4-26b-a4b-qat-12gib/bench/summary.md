# Gemma-4-26B-A4B QAT 12GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Gemma-4-26B-A4B QAT 12GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Gemma-4-26B-A4B QAT 12GiB MoE-cache | `gemma4-26b-12gib-moecache` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3060 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 66.2 |
| 2k | 68.4 |
| 8k | 65.1 |
| 16k | 59.2 |
| 30k | 52.4 |

### Prompt processing (tok/s, higher is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 611 |
| 2k | 719 |
| 8k | 879 |
| 16k | 932 |
| 30k | 950 |

### Time to first token (s, lower is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 0.804 |
| 2k | 2.81 |
| 8k | 9.10 |
| 16k | 17.2 |
| 30k | 31.8 |

### Time per output token (ms, lower is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 15.1 |
| 2k | 14.6 |
| 8k | 15.4 |
| 16k | 16.9 |
| 30k | 19.1 |

### Total time (s, lower is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 2.72 |
| 2k | 4.66 |
| 8k | 11.1 |
| 16k | 19.3 |
| 30k | 34.2 |

### Peak memory (GiB, lower is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 10.1 |
| 2k | 10.1 |
| 8k | 10.1 |
| 16k | 10.1 |
| 30k | 10.1 |

### Output bytes per second (B/s, higher is better)

| Context | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 0.5k | 341 |
| 2k | 353 |
| 8k | 356 |
| 16k | 299 |
| 30k | 257 |

## Concurrency

### Aggregate (tok/s)

| Streams | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 1 | 55.3 |

### Per stream (tok/s)

| Streams | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 1 | 58.9 |

### TTFT p50 (s)

| Streams | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 1 | 0.643 |

### TTFT p95 (s)

| Streams | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 1 | 0.743 |

### TPOT (ms)

| Streams | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 1 | 17.0 |

### Peak memory (GiB)

| Streams | Gemma-4-26B-A4B QAT 12GiB MoE-cache |
|---|---|
| 1 | 10.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
