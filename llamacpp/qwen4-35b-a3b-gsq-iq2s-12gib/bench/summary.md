# Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 | `qwen4-35b-a3b-gsq-iq2s-12gib-mtp2` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 3060 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 76.9 |
| 2k | 64.6 |
| 8k | 69.5 |
| 16k | 70.1 |
| 30k | 70.1 |

### Prompt processing (tok/s, higher is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 623 |
| 2k | 817 |
| 8k | 911 |
| 16k | 910 |
| 30k | 894 |

### Time to first token (s, lower is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 0.821 |
| 2k | 2.47 |
| 8k | 8.78 |
| 16k | 17.7 |
| 30k | 33.7 |

### Time per output token (ms, lower is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 13.0 |
| 2k | 15.5 |
| 8k | 14.4 |
| 16k | 14.3 |
| 30k | 14.3 |

### Total time (s, lower is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 2.41 |
| 2k | 4.44 |
| 8k | 10.6 |
| 16k | 19.5 |
| 30k | 35.7 |

### Peak memory (GiB, lower is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 9.81 |
| 2k | 9.82 |
| 8k | 9.82 |
| 16k | 9.83 |
| 30k | 9.83 |

### Output bytes per second (B/s, higher is better)

| Context | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 0.5k | 369 |
| 2k | 323 |
| 8k | 346 |
| 16k | 344 |
| 30k | 344 |

## Concurrency

### Aggregate (tok/s)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 60.5 |

### Per stream (tok/s)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 64.7 |

### TTFT p50 (s)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 0.525 |

### TTFT p95 (s)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 0.579 |

### TPOT (ms)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 15.5 |

### Draft acceptance (%)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 58.6% |

### Tok/verify (τ) (tok/step)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 2.16 |

### Peak memory (GiB)

| Streams | Qwen4-35B-A3B GSQ-IQ2_S 12GiB MTP2 |
|---|---|
| 1 | 9.83 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
