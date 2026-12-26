# MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 | `minimax-m3-nvfp4-4x80gib` | 2026-12-26 | keystone=0.6.0, engine=sglang-1.0.1, gpu=4x RTX PRO 6000 Blackwell Max-Q (TP=4), quant=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 88.4 |
| 2k | 86.9 |
| 8k | 86.3 |
| 16k | 85.6 |
| 30k | 84.1 |
| 60k | 81.6 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 4,500 |
| 2k | 5,134 |
| 8k | 6,006 |
| 16k | 6,203 |
| 30k | 6,034 |
| 60k | 5,849 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 0.110 |
| 2k | 0.396 |
| 8k | 1.33 |
| 16k | 2.58 |
| 30k | 5.00 |
| 60k | 10.4 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 11.3 |
| 2k | 11.5 |
| 8k | 11.6 |
| 16k | 11.7 |
| 30k | 11.9 |
| 60k | 12.2 |

### Total time (s, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 1.58 |
| 2k | 1.86 |
| 8k | 2.80 |
| 16k | 4.06 |
| 30k | 6.51 |
| 60k | 12.0 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 66.6 |
| 2k | 66.6 |
| 8k | 66.7 |
| 16k | 66.7 |
| 30k | 66.7 |
| 60k | 66.7 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 0.5k | 434 |
| 2k | 419 |
| 8k | 455 |
| 16k | 447 |
| 30k | 438 |
| 60k | 403 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 1 | 87.3 |
| 2 | 156 |
| 4 | 261 |
| 8 | 426 |

### Per stream (tok/s)

| Streams | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 1 | 88.1 |
| 2 | 79.0 |
| 4 | 66.0 |
| 8 | 53.8 |

### TTFT p50 (s)

| Streams | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 1 | 0.069 |
| 2 | 0.096 |
| 4 | 0.099 |
| 8 | 0.108 |

### TTFT p95 (s)

| Streams | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 1 | 0.084 |
| 2 | 0.150 |
| 4 | 0.182 |
| 8 | 0.158 |

### TPOT (ms)

| Streams | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 1 | 11.3 |
| 2 | 12.7 |
| 4 | 15.1 |
| 8 | 18.6 |

### Peak memory (GiB)

| Streams | MiniMax-M3 NVFP4 TP=4 SGLang 1.0.1 |
|---|---|
| 1 | 66.7 |
| 2 | 66.7 |
| 4 | 66.7 |
| 8 | 66.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
