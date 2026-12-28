# MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) | `minimax-m3-iq1s-gb10-96gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 (128 GiB unified), quant=IQ1_S+DSpark-Q8_0 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 19.9 |
| 2k | 18.3 |
| 8k | 17.5 |
| 16k | 17.0 |
| 30k | 13.3 |
| 60k | 9.57 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 412 |
| 2k | 412 |
| 8k | 381 |
| 16k | 340 |
| 30k | 283 |
| 60k | 206 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 1.19 |
| 2k | 4.93 |
| 8k | 21.1 |
| 16k | 47.1 |
| 30k | 107 |
| 60k | 296 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 50.3 |
| 2k | 54.6 |
| 8k | 57.0 |
| 16k | 58.7 |
| 30k | 75.3 |
| 60k | 104 |

### Total time (s, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 7.58 |
| 2k | 11.9 |
| 8k | 28.4 |
| 16k | 54.5 |
| 30k | 117 |
| 60k | 308 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 101 |
| 2k | 101 |
| 8k | 101 |
| 16k | 101 |
| 30k | 102 |
| 60k | 104 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 0.5k | 105 |
| 2k | 95.2 |
| 8k | 94.3 |
| 16k | 90.6 |
| 30k | 68.3 |
| 60k | 47.9 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 18.1 |

### Per stream (tok/s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 18.4 |

### TTFT p50 (s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 0.560 |

### TTFT p95 (s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 0.602 |

### TPOT (ms)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 54.3 |

### Draft acceptance (%)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 24.1% |

### Tok/verify (τ) (tok/step)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 2.67 |

### Peak memory (GiB)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified (1x64k) |
|---|---|
| 1 | 105 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
