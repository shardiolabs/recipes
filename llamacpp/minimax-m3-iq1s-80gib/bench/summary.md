# MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark | `minimax-m3-iq1s-80gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1fd, gpu=NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB), quant=IQ1_S+DSpark-Q8_0 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 80.4 |
| 2k | 78.6 |
| 8k | 73.2 |
| 16k | 62.8 |
| 30k | 50.7 |
| 60k | 45.9 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 580 |
| 2k | 658 |
| 8k | 684 |
| 16k | 641 |
| 30k | 590 |
| 60k | 447 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 0.827 |
| 2k | 3.05 |
| 8k | 11.9 |
| 16k | 25.0 |
| 30k | 51.1 |
| 60k | 136 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 12.4 |
| 2k | 12.7 |
| 8k | 13.7 |
| 16k | 15.9 |
| 30k | 19.7 |
| 60k | 21.8 |

### Total time (s, lower is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 2.41 |
| 2k | 4.66 |
| 8k | 13.5 |
| 16k | 27.0 |
| 30k | 53.6 |
| 60k | 139 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 70.1 |
| 2k | 70.1 |
| 8k | 70.1 |
| 16k | 70.1 |
| 30k | 70.1 |
| 60k | 70.7 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 409 |
| 2k | 413 |
| 8k | 398 |
| 16k | 339 |
| 30k | 270 |
| 60k | 234 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 41.5 |
| 2 | 52.1 |

### Per stream (tok/s)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 43.7 |
| 2 | 30.5 |

### TTFT p50 (s)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 0.656 |
| 2 | 0.974 |

### TTFT p95 (s)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 0.774 |
| 2 | 0.977 |

### TPOT (ms)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 22.9 |
| 2 | 32.8 |

### Draft acceptance (%)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 19.8% |
| 2 | 25.7% |

### Tok/verify (τ) (tok/step)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 2.37 |
| 2 | 2.78 |

### Peak memory (GiB)

| Streams | MiniMax-M3 IQ1_S 80GiB MoE-cache + DSpark |
|---|---|
| 1 | 70.7 |
| 2 | 70.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
