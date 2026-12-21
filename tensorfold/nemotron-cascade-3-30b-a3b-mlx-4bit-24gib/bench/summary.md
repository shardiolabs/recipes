# TensorFold 1.4.7 MLX-4bit (24 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with TensorFold 1.4.7 MLX-4bit (24 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| TensorFold 1.4.7 MLX-4bit (24 GiB) | `cascade3-tensorfold-24gib` | 2026-12-20 | keystone=0.5.0, engine=tensorfold-1.4.7, gpu=RTX-PRO-6000-Blackwell-96GB, precision=MLX-4bit |

## Context sweep

### Generation (tok/s, higher is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 302 |
| 2k | 302 |
| 8k | 297 |
| 16k | 292 |
| 30k | 282 |

### Prompt processing (tok/s, higher is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 8,410 |
| 2k | 20,144 |
| 8k | 25,514 |
| 16k | 25,505 |
| 30k | 23,390 |

### Time to first token (s, lower is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 0.060 |
| 2k | 0.101 |
| 8k | 0.312 |
| 16k | 0.626 |
| 30k | 1.29 |

### Time per output token (ms, lower is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 3.31 |
| 2k | 3.31 |
| 8k | 3.36 |
| 16k | 3.43 |
| 30k | 3.54 |

### Total time (s, lower is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 0.480 |
| 2k | 0.522 |
| 8k | 0.739 |
| 16k | 1.06 |
| 30k | 1.74 |

### Peak memory (GiB, lower is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 20.2 |
| 2k | 20.2 |
| 8k | 20.2 |
| 16k | 20.2 |
| 30k | 20.2 |

### Output bytes per second (B/s, higher is better)

| Context | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 0.5k | 1,378 |
| 2k | 1,351 |
| 8k | 1,405 |
| 16k | 1,282 |
| 30k | 1,312 |

## Concurrency

### Aggregate (tok/s)

| Streams | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 1 | 299 |
| 2 | 536 |
| 4 | 848 |

### Per stream (tok/s)

| Streams | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 1 | 312 |
| 2 | 276 |
| 4 | 219 |

### TTFT p50 (s)

| Streams | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 1 | 0.074 |
| 2 | 0.066 |
| 4 | 0.080 |

### TTFT p95 (s)

| Streams | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 1 | 0.075 |
| 2 | 0.152 |
| 4 | 0.125 |

### TPOT (ms)

| Streams | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 1 | 3.20 |
| 2 | 3.63 |
| 4 | 4.57 |

### Peak memory (GiB)

| Streams | TensorFold 1.4.7 MLX-4bit (24 GiB) |
|---|---|
| 1 | 20.2 |
| 2 | 20.2 |
| 4 | 20.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
