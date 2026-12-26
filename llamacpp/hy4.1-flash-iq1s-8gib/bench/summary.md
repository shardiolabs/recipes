# Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) | `hy41-flash-iq1s-8gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-9835ebd, gpu=NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 17.6 |
| 2k | 13.4 |
| 8k | 13.2 |
| 16k | 12.8 |
| 30k | 13.4 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 340 |
| 2k | 407 |
| 8k | 441 |
| 16k | 445 |
| 30k | 471 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 1.50 |
| 2k | 4.92 |
| 8k | 18.4 |
| 16k | 35.9 |
| 30k | 64.0 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 56.9 |
| 2k | 74.7 |
| 8k | 75.9 |
| 16k | 78.2 |
| 30k | 74.5 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 8.72 |
| 2k | 14.4 |
| 8k | 28.0 |
| 16k | 45.8 |
| 30k | 73.4 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 6.30 |
| 2k | 6.30 |
| 8k | 6.30 |
| 16k | 6.30 |
| 30k | 6.30 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 0.5k | 89.8 |
| 2k | 74.2 |
| 8k | 69.8 |
| 16k | 72.7 |
| 30k | 67.0 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 1 | 13.7 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 1 | 14.1 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 1 | 0.927 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 1 | 0.948 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 1 | 71.1 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (8 GiB CPU-MoE, 1x32k) |
|---|---|
| 1 | 6.30 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
