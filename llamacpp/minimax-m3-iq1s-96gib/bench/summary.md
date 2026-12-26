# MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark | `minimax-m3-iq1s-96gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1fd, gpu=NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB), quant=IQ1_S+DSpark-Q8_0 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 77.4 |
| 2k | 77.3 |
| 8k | 70.8 |
| 16k | 67.1 |
| 30k | 54.3 |
| 60k | 44.2 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 697 |
| 2k | 790 |
| 8k | 815 |
| 16k | 759 |
| 30k | 633 |
| 60k | 466 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 0.701 |
| 2k | 2.56 |
| 8k | 9.98 |
| 16k | 21.1 |
| 30k | 47.6 |
| 60k | 130 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 12.9 |
| 2k | 12.9 |
| 8k | 14.1 |
| 16k | 14.9 |
| 30k | 18.4 |
| 60k | 22.6 |

### Total time (s, lower is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 2.36 |
| 2k | 4.18 |
| 8k | 11.8 |
| 16k | 23.1 |
| 30k | 50.0 |
| 60k | 133 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 85.0 |
| 2k | 85.0 |
| 8k | 85.0 |
| 16k | 85.0 |
| 30k | 85.0 |
| 60k | 85.5 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 394 |
| 2k | 396 |
| 8k | 375 |
| 16k | 355 |
| 30k | 286 |
| 60k | 237 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 39.7 |
| 2 | 59.3 |

### Per stream (tok/s)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 41.8 |
| 2 | 33.5 |

### TTFT p50 (s)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 0.654 |
| 2 | 0.841 |

### TTFT p95 (s)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 0.702 |
| 2 | 1.11 |

### TPOT (ms)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 24.0 |
| 2 | 30.0 |

### Draft acceptance (%)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 19.8% |
| 2 | 24.7% |

### Tok/verify (τ) (tok/step)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 2.37 |
| 2 | 2.71 |

### Peak memory (GiB)

| Streams | MiniMax-M3 IQ1_S 96GiB MoE-cache + DSpark |
|---|---|
| 1 | 85.5 |
| 2 | 85.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
