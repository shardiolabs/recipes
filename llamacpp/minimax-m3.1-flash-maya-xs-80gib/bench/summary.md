# MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k | `minimax-m31-flash-maya-xs-80gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA A100-SXM4-80GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 34.9 |
| 2k | 37.8 |
| 8k | 33.9 |
| 16k | 33.1 |
| 30k | 31.4 |
| 60k | 27.0 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 280 |
| 2k | 290 |
| 8k | 277 |
| 16k | 266 |
| 30k | 242 |
| 60k | 205 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 1.74 |
| 2k | 7.02 |
| 8k | 29.0 |
| 16k | 60.3 |
| 30k | 124 |
| 60k | 294 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 28.6 |
| 2k | 26.4 |
| 8k | 29.5 |
| 16k | 30.2 |
| 30k | 31.8 |
| 60k | 37.1 |

### Total time (s, lower is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 5.37 |
| 2k | 10.4 |
| 8k | 32.5 |
| 16k | 63.8 |
| 30k | 128 |
| 60k | 299 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 79.0 |
| 2k | 79.0 |
| 8k | 79.0 |
| 16k | 79.0 |
| 30k | 79.0 |
| 60k | 79.1 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 0.5k | 173 |
| 2k | 197 |
| 8k | 176 |
| 16k | 164 |
| 30k | 165 |
| 60k | 135 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 30.5 |
| 2 | 32.1 |

### Per stream (tok/s)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 32.6 |
| 2 | 17.4 |

### TTFT p50 (s)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 1.14 |
| 2 | 1.68 |

### TTFT p95 (s)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 1.21 |
| 2 | 1.81 |

### TPOT (ms)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 30.6 |
| 2 | 57.4 |

### Draft acceptance (%)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 26.9% |
| 2 | 25.5% |

### Tok/verify (τ) (tok/step)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 2.87 |
| 2 | 2.76 |

### Peak memory (GiB)

| Streams | MiniMax-M3.1-Flash Maya-XS 80GiB DSpark 64k |
|---|---|
| 1 | 79.1 |
| 2 | 79.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
