# Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) | `mistral-5-nano-mxfp4-24gib-static` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA RTX PRO 4000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 42.7 |
| 2k | 43.4 |
| 8k | 39.7 |
| 16k | 40.9 |
| 30k | 38.6 |
| 60k | 36.3 |

### Prompt processing (tok/s, higher is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 461 |
| 2k | 596 |
| 8k | 623 |
| 16k | 622 |
| 30k | 604 |
| 60k | 585 |

### Time to first token (s, lower is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 1.12 |
| 2k | 3.38 |
| 8k | 12.9 |
| 16k | 25.8 |
| 30k | 49.9 |
| 60k | 104 |

### Time per output token (ms, lower is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 23.4 |
| 2k | 23.1 |
| 8k | 25.2 |
| 16k | 24.4 |
| 30k | 25.9 |
| 60k | 27.6 |

### Total time (s, lower is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 4.06 |
| 2k | 6.31 |
| 8k | 16.0 |
| 16k | 28.9 |
| 30k | 53.0 |
| 60k | 107 |

### Peak memory (GiB, lower is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 17.9 |
| 2k | 17.9 |
| 8k | 17.9 |
| 16k | 17.9 |
| 30k | 17.9 |
| 60k | 17.9 |

### Output bytes per second (B/s, higher is better)

| Context | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 0.5k | 219 |
| 2k | 219 |
| 8k | 208 |
| 16k | 227 |
| 30k | 195 |
| 60k | 187 |

## Concurrency

### Aggregate (tok/s)

| Streams | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 1 | 42.4 |
| 2 | 54.7 |

### Per stream (tok/s)

| Streams | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 1 | 44.6 |
| 2 | 28.9 |

### TTFT p50 (s)

| Streams | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 1 | 0.626 |
| 2 | 1.04 |

### TTFT p95 (s)

| Streams | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 1 | 0.660 |
| 2 | 1.25 |

### TPOT (ms)

| Streams | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 1 | 22.4 |
| 2 | 34.6 |

### Peak memory (GiB)

| Streams | Mistral-5-Nano MXFP4 24GiB 64k (--n-cpu-moe 29) |
|---|---|
| 1 | 17.9 |
| 2 | 17.9 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
