# MiniMax-M3 IQ1_S 24GiB MoE-cache

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 IQ1_S 24GiB MoE-cache.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 IQ1_S 24GiB MoE-cache | `minimax-m3-iq1s-24gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1fd, gpu=NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB), quant=IQ1_S |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 12.9 |
| 2k | 12.4 |
| 8k | 12.6 |
| 16k | 12.6 |
| 30k | 12.1 |
| 60k | 11.8 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 221 |
| 2k | 264 |
| 8k | 281 |
| 16k | 286 |
| 30k | 285 |
| 60k | 258 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 2.19 |
| 2k | 7.77 |
| 8k | 28.4 |
| 16k | 55.9 |
| 30k | 106 |
| 60k | 236 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 77.5 |
| 2k | 80.7 |
| 8k | 79.4 |
| 16k | 79.4 |
| 30k | 82.5 |
| 60k | 84.6 |

### Total time (s, lower is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 12.0 |
| 2k | 17.9 |
| 8k | 38.5 |
| 16k | 66.0 |
| 30k | 116 |
| 60k | 247 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 18.2 |
| 2k | 18.2 |
| 8k | 18.2 |
| 16k | 18.2 |
| 30k | 18.2 |
| 60k | 18.2 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 0.5k | 66.7 |
| 2k | 66.2 |
| 8k | 66.7 |
| 16k | 68.1 |
| 30k | 62.1 |
| 60k | 62.5 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 1 | 12.0 |

### Per stream (tok/s)

| Streams | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 1 | 12.4 |

### TTFT p50 (s)

| Streams | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 1 | 1.43 |

### TTFT p95 (s)

| Streams | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 1 | 1.51 |

### TPOT (ms)

| Streams | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 1 | 80.9 |

### Peak memory (GiB)

| Streams | MiniMax-M3 IQ1_S 24GiB MoE-cache |
|---|---|
| 1 | 18.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
