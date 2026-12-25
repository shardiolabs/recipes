# GPT-OSS-120B MXFP4 8GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GPT-OSS-120B MXFP4 8GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GPT-OSS-120B MXFP4 8GiB MoE-cache | `gpt-oss-120b-mxfp4-8gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3070 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 5.10 |
| 2k | 5.07 |
| 8k | 5.01 |
| 16k | 4.99 |
| 30k | 4.94 |

### Prompt processing (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 72.5 |
| 2k | 104 |
| 8k | 109 |
| 16k | 111 |
| 30k | 113 |

### Time to first token (s, lower is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 6.85 |
| 2k | 20.0 |
| 8k | 73.4 |
| 16k | 144 |
| 30k | 267 |

### Time per output token (ms, lower is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 196 |
| 2k | 197 |
| 8k | 200 |
| 16k | 201 |
| 30k | 202 |

### Total time (s, lower is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 31.9 |
| 2k | 45.0 |
| 8k | 98.4 |
| 16k | 170 |
| 30k | 293 |

### Peak memory (GiB, lower is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 6.06 |
| 2k | 6.06 |
| 8k | 6.06 |
| 16k | 6.06 |
| 30k | 6.06 |

### Output bytes per second (B/s, higher is better)

| Context | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 0.5k | 26.3 |
| 2k | 25.4 |
| 8k | 24.9 |
| 16k | 25.1 |
| 30k | 24.6 |

## Concurrency

### Aggregate (tok/s)

| Streams | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 4.67 |

### Per stream (tok/s)

| Streams | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 4.90 |

### TTFT p50 (s)

| Streams | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 5.51 |

### TTFT p95 (s)

| Streams | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 5.60 |

### TPOT (ms)

| Streams | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 204 |

### Peak memory (GiB)

| Streams | GPT-OSS-120B MXFP4 8GiB MoE-cache |
|---|---|
| 1 | 6.06 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
