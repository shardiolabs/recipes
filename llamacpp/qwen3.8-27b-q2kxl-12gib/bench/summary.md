# Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU | `qwen38-27b-q2kxl-12gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3060 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 19.7 |
| 2k | 19.4 |
| 8k | 18.4 |
| 16k | 17.3 |
| 30k | 15.6 |

### Prompt processing (tok/s, higher is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 424 |
| 2k | 512 |
| 8k | 536 |
| 16k | 520 |
| 30k | 485 |

### Time to first token (s, lower is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 1.17 |
| 2k | 3.98 |
| 8k | 14.9 |
| 16k | 30.8 |
| 30k | 62.2 |

### Time per output token (ms, lower is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 50.8 |
| 2k | 51.7 |
| 8k | 54.2 |
| 16k | 57.8 |
| 30k | 64.3 |

### Total time (s, lower is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 7.66 |
| 2k | 10.5 |
| 8k | 21.9 |
| 16k | 38.1 |
| 30k | 70.4 |

### Peak memory (GiB, lower is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 10.2 |
| 2k | 10.2 |
| 8k | 10.2 |
| 16k | 10.2 |
| 30k | 10.2 |

### Output bytes per second (B/s, higher is better)

| Context | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 0.5k | 103 |
| 2k | 94.9 |
| 8k | 91.4 |
| 16k | 85.9 |
| 30k | 75.2 |

## Concurrency

### Aggregate (tok/s)

| Streams | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 1 | 19.4 |

### Per stream (tok/s)

| Streams | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 1 | 19.7 |

### TTFT p50 (s)

| Streams | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 1 | 0.489 |

### TTFT p95 (s)

| Streams | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 1 | 0.504 |

### TPOT (ms)

| Streams | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 1 | 50.8 |

### Peak memory (GiB)

| Streams | Qwen3.8-27B UD-Q2_K_XL 12GiB All-GPU |
|---|---|
| 1 | 10.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
