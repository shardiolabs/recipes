# GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache).

| Series | Model | Measured | Meta |
|---|---|---|---|
| GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) | `gpt-oss-120b-mxfp4-24gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA RTX PRO 4000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 30.1 |
| 2k | 30.4 |
| 8k | 30.5 |
| 16k | 32.4 |
| 30k | 29.2 |

### Prompt processing (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 198 |
| 2k | 217 |
| 8k | 262 |
| 16k | 268 |
| 30k | 265 |

### Time to first token (s, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 2.57 |
| 2k | 9.45 |
| 8k | 30.4 |
| 16k | 60.4 |
| 30k | 114 |

### Time per output token (ms, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 33.3 |
| 2k | 32.9 |
| 8k | 32.8 |
| 16k | 30.9 |
| 30k | 34.2 |

### Total time (s, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 6.80 |
| 2k | 13.8 |
| 8k | 34.7 |
| 16k | 64.4 |
| 30k | 118 |

### Peak memory (GiB, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 21.1 |
| 2k | 21.1 |
| 8k | 21.1 |
| 16k | 21.1 |
| 30k | 21.1 |

### Output bytes per second (B/s, higher is better)

| Context | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 0.5k | 147 |
| 2k | 149 |
| 8k | 152 |
| 16k | 163 |
| 30k | 145 |

## Concurrency

### Aggregate (tok/s)

| Streams | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 1 | 25.0 |
| 2 | 18.8 |
| 3 | 20.1 |
| 4 | 18.5 |

### Per stream (tok/s)

| Streams | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 1 | 27.5 |
| 2 | 10.0 |
| 3 | 7.06 |
| 4 | 4.83 |

### TTFT p50 (s)

| Streams | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 1 | 1.77 |
| 2 | 3.24 |
| 3 | 4.26 |
| 4 | 4.62 |

### TTFT p95 (s)

| Streams | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 1 | 1.87 |
| 2 | 3.46 |
| 3 | 4.72 |
| 4 | 5.36 |

### TPOT (ms)

| Streams | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 1 | 36.4 |
| 2 | 99.7 |
| 3 | 142 |
| 4 | 207 |

### Peak memory (GiB)

| Streams | GPT-OSS-120B MXFP4 24GiB (4x32k MoE-cache) |
|---|---|
| 1 | 21.1 |
| 2 | 21.1 |
| 3 | 21.1 |
| 4 | 21.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
