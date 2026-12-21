# llama.cpp Q5_0_XL (32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q5_0_XL (32 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q5_0_XL (32 GiB) | `cascade3-llamacpp-32gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-Q5_0_XL |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 294 |
| 2k | 292 |
| 8k | 283 |
| 16k | 277 |
| 30k | 261 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 7,254 |
| 2k | 10,628 |
| 8k | 12,848 |
| 16k | 13,198 |
| 30k | 13,151 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 0.070 |
| 2k | 0.189 |
| 8k | 0.625 |
| 16k | 1.21 |
| 30k | 2.30 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 3.40 |
| 2k | 3.43 |
| 8k | 3.54 |
| 16k | 3.62 |
| 30k | 3.84 |

### Total time (s, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 0.502 |
| 2k | 0.626 |
| 8k | 1.08 |
| 16k | 1.67 |
| 30k | 2.78 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 25.5 |
| 2k | 25.5 |
| 8k | 25.5 |
| 16k | 25.5 |
| 30k | 25.5 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 0.5k | 1,450 |
| 2k | 1,417 |
| 8k | 1,350 |
| 16k | 1,396 |
| 30k | 1,210 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 1 | 293 |
| 2 | 438 |
| 4 | 586 |

### Per stream (tok/s)

| Streams | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 1 | 300 |
| 2 | 226 |
| 4 | 154 |

### TTFT p50 (s)

| Streams | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 1 | 0.046 |
| 2 | 0.077 |
| 4 | 0.169 |

### TTFT p95 (s)

| Streams | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 1 | 0.046 |
| 2 | 0.082 |
| 4 | 0.176 |

### TPOT (ms)

| Streams | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 1 | 3.33 |
| 2 | 4.43 |
| 4 | 6.50 |

### Peak memory (GiB)

| Streams | llama.cpp Q5_0_XL (32 GiB) |
|---|---|
| 1 | 25.5 |
| 2 | 25.5 |
| 4 | 25.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
