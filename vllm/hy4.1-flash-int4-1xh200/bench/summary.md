# Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) | `hy41-flash-int4-vllm-1xh200` | 2026-12-26 | keystone=0.6.0, engine=vllm-hy41-flash, gpu=1x NVIDIA H200 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 176 |
| 2k | 164 |
| 8k | 180 |
| 16k | 173 |
| 30k | 169 |
| 60k | 202 |
| 110k | 146 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 828 |
| 2k | 3,225 |
| 8k | 11,869 |
| 16k | 16,601 |
| 30k | 17,106 |
| 60k | 17,175 |
| 110k | 17,181 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 0.614 |
| 2k | 0.630 |
| 8k | 0.672 |
| 16k | 0.961 |
| 30k | 1.76 |
| 60k | 3.52 |
| 110k | 6.45 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 5.67 |
| 2k | 6.08 |
| 8k | 5.55 |
| 16k | 5.79 |
| 30k | 5.93 |
| 60k | 4.96 |
| 110k | 6.85 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 1.30 |
| 2k | 1.41 |
| 8k | 1.37 |
| 16k | 1.78 |
| 30k | 2.51 |
| 60k | 4.15 |
| 110k | 7.40 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 125 |
| 2k | 125 |
| 8k | 125 |
| 16k | 125 |
| 30k | 125 |
| 60k | 125 |
| 110k | 125 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 0.5k | 903 |
| 2k | 873 |
| 8k | 885 |
| 16k | 825 |
| 30k | 828 |
| 60k | 1,010 |
| 110k | 721 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 1 | 135 |
| 2 | 220 |
| 4 | 332 |
| 8 | 479 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 1 | 140 |
| 2 | 133 |
| 4 | 101 |
| 8 | 76.3 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 1 | 0.147 |
| 2 | 0.286 |
| 4 | 0.341 |
| 8 | 0.538 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 1 | 0.234 |
| 2 | 0.296 |
| 4 | 0.476 |
| 8 | 0.609 |

### TPOT (ms)

| Streams | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 1 | 7.14 |
| 2 | 7.51 |
| 4 | 9.95 |
| 8 | 13.1 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash INT4 + DFly2.1 on vLLM (1x H200 141 GiB, 131k) |
|---|---|
| 1 | 125 |
| 2 | 125 |
| 4 | 125 |
| 8 | 125 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
