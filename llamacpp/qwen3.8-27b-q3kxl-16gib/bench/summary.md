# Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP | `qwen38-27b-q3kxl-16gib-mtp` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 5060 Ti |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 66.4 |
| 2k | 56.5 |
| 8k | 52.6 |
| 16k | 45.7 |
| 30k | 41.6 |

### Prompt processing (tok/s, higher is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 622 |
| 2k | 879 |
| 8k | 1,002 |
| 16k | 982 |
| 30k | 921 |

### Time to first token (s, lower is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 0.810 |
| 2k | 2.32 |
| 8k | 7.96 |
| 16k | 16.3 |
| 30k | 32.7 |

### Time per output token (ms, lower is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 15.1 |
| 2k | 17.7 |
| 8k | 19.0 |
| 16k | 21.9 |
| 30k | 24.1 |

### Total time (s, lower is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 2.72 |
| 2k | 4.57 |
| 8k | 10.4 |
| 16k | 19.1 |
| 30k | 36.0 |

### Peak memory (GiB, lower is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 14.3 |
| 2k | 14.3 |
| 8k | 14.3 |
| 16k | 14.3 |
| 30k | 14.3 |

### Output bytes per second (B/s, higher is better)

| Context | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 0.5k | 348 |
| 2k | 271 |
| 8k | 243 |
| 16k | 210 |
| 30k | 187 |

## Concurrency

### Aggregate (tok/s)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 48.1 |

### Per stream (tok/s)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 50.5 |

### TTFT p50 (s)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 0.459 |

### TTFT p95 (s)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 0.515 |

### TPOT (ms)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 19.8 |

### Draft acceptance (%)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 65.9% |

### Tok/verify (τ) (tok/step)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 2.31 |

### Peak memory (GiB)

| Streams | Qwen3.8-27B UD-Q3_K_XL 16GiB All-GPU MTP |
|---|---|
| 1 | 14.3 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
