# MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0.

| Series | Model | Measured | Meta |
|---|---|---|---|
| MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 | `minimax-m3-nvfp4-4x80gib` | 2026-12-26 | keystone=0.6.0, engine=vllm-0.35.0, gpu=4x RTX PRO 6000 Blackwell Max-Q (TP=4), quant=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 52.8 |
| 2k | 52.6 |
| 8k | 52.4 |
| 16k | 52.3 |
| 30k | 51.9 |
| 60k | 51.1 |

### Prompt processing (tok/s, higher is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 2,706 |
| 2k | 5,757 |
| 8k | 7,284 |
| 16k | 7,223 |
| 30k | 7,184 |
| 60k | 6,949 |

### Time to first token (s, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 0.177 |
| 2k | 0.348 |
| 8k | 1.10 |
| 16k | 2.23 |
| 30k | 4.21 |
| 60k | 8.74 |

### Time per output token (ms, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 18.9 |
| 2k | 19.0 |
| 8k | 19.1 |
| 16k | 19.1 |
| 30k | 19.3 |
| 60k | 19.6 |

### Total time (s, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 2.56 |
| 2k | 2.76 |
| 8k | 3.57 |
| 16k | 4.66 |
| 30k | 6.65 |
| 60k | 11.2 |

### Peak memory (GiB, lower is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 66.2 |
| 2k | 66.2 |
| 8k | 67.4 |
| 16k | 68.2 |
| 30k | 68.2 |
| 60k | 68.2 |

### Output bytes per second (B/s, higher is better)

| Context | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 0.5k | 223 |
| 2k | 275 |
| 8k | 226 |
| 16k | 284 |
| 30k | 230 |
| 60k | 262 |

## Concurrency

### Aggregate (tok/s)

| Streams | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 1 | 51.9 |
| 2 | 93.0 |
| 4 | 163 |
| 8 | 282 |

### Per stream (tok/s)

| Streams | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 1 | 52.7 |
| 2 | 47.5 |
| 4 | 41.7 |
| 8 | 36.0 |

### TTFT p50 (s)

| Streams | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 1 | 0.165 |
| 2 | 0.240 |
| 4 | 0.304 |
| 8 | 0.326 |

### TTFT p95 (s)

| Streams | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 1 | 0.240 |
| 2 | 0.340 |
| 4 | 0.391 |
| 8 | 0.336 |

### TPOT (ms)

| Streams | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 1 | 19.0 |
| 2 | 21.0 |
| 4 | 24.0 |
| 8 | 27.8 |

### Peak memory (GiB)

| Streams | MiniMax-M3 NVFP4 TP=4 vLLM 0.35.0 |
|---|---|
| 1 | 68.2 |
| 2 | 68.2 |
| 4 | 68.2 |
| 8 | 68.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
