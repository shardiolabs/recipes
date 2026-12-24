# GPT-OSS-120B MXFP4 16GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GPT-OSS-120B MXFP4 16GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GPT-OSS-120B MXFP4 16GiB MoE-cache | `gpt-oss-120b-mxfp4-16gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 5060 Ti |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 5.77 |
| 2k | 7.86 |
| 8k | 9.57 |
| 16k | 7.83 |
| 30k | 9.33 |

### Prompt processing (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 46.5 |
| 2k | 64.2 |
| 8k | 93.1 |
| 16k | 80.2 |
| 30k | 109 |

### Time to first token (s, lower is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 10.7 |
| 2k | 31.9 |
| 8k | 85.8 |
| 16k | 199 |
| 30k | 276 |

### Time per output token (ms, lower is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 173 |
| 2k | 127 |
| 8k | 104 |
| 16k | 128 |
| 30k | 107 |

### Total time (s, lower is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 32.7 |
| 2k | 48.8 |
| 8k | 96.2 |
| 16k | 215 |
| 30k | 288 |

### Peak memory (GiB, lower is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 13.7 |
| 2k | 13.7 |
| 8k | 13.7 |
| 16k | 13.7 |
| 30k | 13.7 |

### Output bytes per second (B/s, higher is better)

| Context | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 0.5k | 28.8 |
| 2k | 39.5 |
| 8k | 47.8 |
| 16k | 39.1 |
| 30k | 46.0 |

## Concurrency

### Aggregate (tok/s)

| Streams | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 1 | 9.83 |
| 2 | 5.69 |

### Per stream (tok/s)

| Streams | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 1 | 10.6 |
| 2 | 2.99 |

### TTFT p50 (s)

| Streams | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 1 | 3.75 |
| 2 | 8.74 |

### TTFT p95 (s)

| Streams | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 1 | 3.82 |
| 2 | 9.10 |

### TPOT (ms)

| Streams | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 1 | 94.4 |
| 2 | 334 |

### Peak memory (GiB)

| Streams | GPT-OSS-120B MXFP4 16GiB MoE-cache |
|---|---|
| 1 | 13.7 |
| 2 | 13.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
