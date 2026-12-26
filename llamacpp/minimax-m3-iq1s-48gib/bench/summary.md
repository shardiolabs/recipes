# MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark | `minimax-m3-iq1s-48gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1fd, gpu=NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB), quant=IQ1_S+DSpark-Q8_0 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 29.5 |
| 2k | 32.8 |
| 8k | 31.7 |
| 16k | 29.4 |
| 30k | 24.7 |
| 60k | 24.5 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 262 |
| 2k | 333 |
| 8k | 358 |
| 16k | 334 |
| 30k | 346 |
| 60k | 297 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 1.86 |
| 2k | 6.08 |
| 8k | 22.8 |
| 16k | 47.9 |
| 30k | 87.2 |
| 60k | 205 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 33.8 |
| 2k | 30.5 |
| 8k | 31.5 |
| 16k | 34.0 |
| 30k | 40.6 |
| 60k | 40.8 |

### Total time (s, lower is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 6.13 |
| 2k | 9.92 |
| 8k | 26.8 |
| 16k | 52.2 |
| 30k | 92.4 |
| 60k | 210 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 42.1 |
| 2k | 42.1 |
| 8k | 42.1 |
| 16k | 42.1 |
| 30k | 42.1 |
| 60k | 42.7 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 0.5k | 151 |
| 2k | 171 |
| 8k | 169 |
| 16k | 154 |
| 30k | 131 |
| 60k | 122 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 18.6 |
| 2 | 16.7 |

### Per stream (tok/s)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 19.5 |
| 2 | 8.69 |

### TTFT p50 (s)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 1.45 |
| 2 | 2.17 |

### TTFT p95 (s)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 1.50 |
| 2 | 2.58 |

### TPOT (ms)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 51.4 |
| 2 | 115 |

### Draft acceptance (%)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 19.8% |
| 2 | 25.8% |

### Tok/verify (τ) (tok/step)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 2.37 |
| 2 | 2.79 |

### Peak memory (GiB)

| Streams | MiniMax-M3 IQ1_S 48GiB MoE-cache + DSpark |
|---|---|
| 1 | 42.7 |
| 2 | 42.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
