# GPT-OSS-20B MXFP4 12GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GPT-OSS-20B MXFP4 12GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GPT-OSS-20B MXFP4 12GiB MoE-cache | `gpt-oss-20b-12gib-moecache` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3060 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 59.3 |
| 2k | 61.0 |
| 8k | 53.3 |
| 16k | 53.5 |
| 30k | 43.9 |

### Prompt processing (tok/s, higher is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 1,030 |
| 2k | 1,290 |
| 8k | 1,392 |
| 16k | 1,370 |
| 30k | 1,285 |

### Time to first token (s, lower is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 0.491 |
| 2k | 1.59 |
| 8k | 5.80 |
| 16k | 11.7 |
| 30k | 23.5 |

### Time per output token (ms, lower is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 16.9 |
| 2k | 16.4 |
| 8k | 18.8 |
| 16k | 18.7 |
| 30k | 22.8 |

### Total time (s, lower is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 2.68 |
| 2k | 3.63 |
| 8k | 8.12 |
| 16k | 14.1 |
| 30k | 26.4 |

### Peak memory (GiB, lower is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 10.0 |
| 2k | 10.0 |
| 8k | 10.0 |
| 16k | 10.0 |
| 30k | 10.0 |

### Output bytes per second (B/s, higher is better)

| Context | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 0.5k | 294 |
| 2k | 290 |
| 8k | 264 |
| 16k | 256 |
| 30k | 218 |

## Concurrency

### Aggregate (tok/s)

| Streams | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 1 | 58.6 |

### Per stream (tok/s)

| Streams | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 1 | 61.4 |

### TTFT p50 (s)

| Streams | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 1 | 0.419 |

### TTFT p95 (s)

| Streams | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 1 | 0.490 |

### TPOT (ms)

| Streams | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 1 | 16.3 |

### Peak memory (GiB)

| Streams | GPT-OSS-20B MXFP4 12GiB MoE-cache |
|---|---|
| 1 | 10.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
