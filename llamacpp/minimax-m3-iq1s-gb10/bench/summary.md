# MiniMax-M3 IQ1_S + DSpark GB10 Unified

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 IQ1_S + DSpark GB10 Unified.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 IQ1_S + DSpark GB10 Unified | `minimax-m3-iq1s-gb10` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1fd, gpu=NVIDIA GB10 (128 GiB unified), quant=IQ1_S+DSpark-Q8_0 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 20.0 |
| 2k | 17.8 |
| 8k | 16.9 |
| 16k | 15.6 |
| 30k | 14.2 |
| 60k | 8.49 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 395 |
| 2k | 396 |
| 8k | 320 |
| 16k | 282 |
| 30k | 217 |
| 60k | 162 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 1.25 |
| 2k | 5.06 |
| 8k | 25.5 |
| 16k | 56.8 |
| 30k | 139 |
| 60k | 373 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 50.1 |
| 2k | 56.1 |
| 8k | 59.0 |
| 16k | 64.0 |
| 30k | 70.6 |
| 60k | 118 |

### Total time (s, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 7.61 |
| 2k | 12.2 |
| 8k | 32.4 |
| 16k | 64.6 |
| 30k | 149 |
| 60k | 384 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 104 |
| 2k | 104 |
| 8k | 105 |
| 16k | 106 |
| 30k | 108 |
| 60k | 111 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 0.5k | 106 |
| 2k | 95.3 |
| 8k | 90.3 |
| 16k | 80.4 |
| 30k | 66.6 |
| 60k | 46.5 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 12.3 |
| 2 | 21.5 |

### Per stream (tok/s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 12.4 |
| 2 | 11.0 |

### TTFT p50 (s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 0.644 |
| 2 | 1.04 |

### TTFT p95 (s)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 0.646 |
| 2 | 1.39 |

### TPOT (ms)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 80.5 |
| 2 | 90.7 |

### Draft acceptance (%)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 19.2% |
| 2 | 26.8% |

### Tok/verify (τ) (tok/step)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 2.33 |
| 2 | 2.85 |

### Peak memory (GiB)

| Streams | MiniMax-M3 IQ1_S + DSpark GB10 Unified |
|---|---|
| 1 | 111 |
| 2 | 111 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
