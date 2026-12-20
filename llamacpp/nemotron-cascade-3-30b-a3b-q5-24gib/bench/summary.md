# llama.cpp Q5_0 (24 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q5_0 (24 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q5_0 (24 GiB) | `cascade3-llamacpp-24gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-Q5_0 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 308 |
| 2k | 306 |
| 8k | 297 |
| 16k | 285 |
| 30k | 268 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 7,456 |
| 2k | 11,093 |
| 8k | 13,287 |
| 16k | 13,586 |
| 30k | 13,486 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 0.067 |
| 2k | 0.181 |
| 8k | 0.602 |
| 16k | 1.18 |
| 30k | 2.24 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 3.25 |
| 2k | 3.27 |
| 8k | 3.36 |
| 16k | 3.50 |
| 30k | 3.73 |

### Total time (s, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 0.481 |
| 2k | 0.598 |
| 8k | 1.03 |
| 16k | 1.62 |
| 30k | 2.71 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 23.1 |
| 2k | 23.1 |
| 8k | 23.1 |
| 16k | 23.1 |
| 30k | 23.1 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 0.5k | 1,410 |
| 2k | 1,405 |
| 8k | 1,254 |
| 16k | 1,350 |
| 30k | 1,220 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 1 | 302 |
| 2 | 454 |
| 4 | 618 |

### Per stream (tok/s)

| Streams | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 1 | 310 |
| 2 | 236 |
| 4 | 161 |

### TTFT p50 (s)

| Streams | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 1 | 0.045 |
| 2 | 0.076 |
| 4 | 0.142 |

### TTFT p95 (s)

| Streams | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 1 | 0.046 |
| 2 | 0.091 |
| 4 | 0.171 |

### TPOT (ms)

| Streams | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 1 | 3.23 |
| 2 | 4.24 |
| 4 | 6.20 |

### Peak memory (GiB)

| Streams | llama.cpp Q5_0 (24 GiB) |
|---|---|
| 1 | 23.1 |
| 2 | 23.1 |
| 4 | 23.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
