# GPT-OSS-20B MXFP4 8GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GPT-OSS-20B MXFP4 8GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GPT-OSS-20B MXFP4 8GiB MoE-cache | `gpt-oss-20b-8gib-moecache` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3070 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 39.2 |
| 2k | 36.9 |
| 8k | 37.3 |
| 16k | 36.6 |
| 30k | 35.2 |

### Prompt processing (tok/s, higher is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 423 |
| 2k | 629 |
| 8k | 728 |
| 16k | 731 |
| 30k | 739 |

### Time to first token (s, lower is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 1.20 |
| 2k | 3.21 |
| 8k | 11.0 |
| 16k | 22.1 |
| 30k | 40.9 |

### Time per output token (ms, lower is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 25.5 |
| 2k | 27.1 |
| 8k | 26.8 |
| 16k | 27.3 |
| 30k | 28.4 |

### Total time (s, lower is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 4.41 |
| 2k | 6.70 |
| 8k | 14.3 |
| 16k | 25.4 |
| 30k | 44.5 |

### Peak memory (GiB, lower is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 6.60 |
| 2k | 6.60 |
| 8k | 6.60 |
| 16k | 6.60 |
| 30k | 6.60 |

### Output bytes per second (B/s, higher is better)

| Context | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 195 |
| 2k | 175 |
| 8k | 187 |
| 16k | 180 |
| 30k | 173 |

## Concurrency

### Aggregate (tok/s)

| Streams | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 35.1 |

### Per stream (tok/s)

| Streams | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 37.3 |

### TTFT p50 (s)

| Streams | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 1.08 |

### TTFT p95 (s)

| Streams | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 1.22 |

### TPOT (ms)

| Streams | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 26.8 |

### Peak memory (GiB)

| Streams | GPT-OSS-20B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 6.60 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
