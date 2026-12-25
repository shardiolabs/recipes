# Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k | `gemma4-31b-iq2m-12gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3060 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 14.8 |
| 2k | 14.1 |
| 8k | 13.4 |
| 14k | 12.6 |

### Prompt processing (tok/s, higher is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 401 |
| 2k | 411 |
| 8k | 422 |
| 14k | 407 |

### Time to first token (s, lower is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 1.25 |
| 2k | 5.04 |
| 8k | 19.0 |
| 14k | 34.5 |

### Time per output token (ms, lower is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 67.7 |
| 2k | 70.8 |
| 8k | 74.8 |
| 14k | 79.1 |

### Total time (s, lower is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 9.84 |
| 2k | 14.0 |
| 8k | 28.4 |
| 14k | 44.5 |

### Peak memory (GiB, lower is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 11.1 |
| 2k | 11.1 |
| 8k | 11.1 |
| 14k | 11.1 |

### Output bytes per second (B/s, higher is better)

| Context | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 0.5k | 79.4 |
| 2k | 75.3 |
| 8k | 72.7 |
| 14k | 66.4 |

## Concurrency

### Aggregate (tok/s)

| Streams | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 1 | 14.9 |

### Per stream (tok/s)

| Streams | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 1 | 15.0 |

### TTFT p50 (s)

| Streams | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 1 | 0.311 |

### TTFT p95 (s)

| Streams | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 1 | 0.315 |

### TPOT (ms)

| Streams | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 1 | 66.7 |

### Peak memory (GiB)

| Streams | Gemma-4-31B UD-IQ2_M 12GiB All-GPU 16k |
|---|---|
| 1 | 11.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
