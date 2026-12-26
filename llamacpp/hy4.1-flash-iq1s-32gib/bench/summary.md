# Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) | `hy41-flash-iq1s-32gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-9835ebd, gpu=NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 69.8 |
| 2k | 69.5 |
| 8k | 67.1 |
| 16k | 64.0 |
| 30k | 57.4 |
| 60k | 48.9 |
| 110k | 39.5 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 805 |
| 2k | 941 |
| 8k | 983 |
| 16k | 951 |
| 30k | 948 |
| 60k | 929 |
| 110k | 894 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 0.608 |
| 2k | 2.14 |
| 8k | 8.10 |
| 16k | 16.8 |
| 30k | 31.8 |
| 60k | 65.0 |
| 110k | 124 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 14.3 |
| 2k | 14.4 |
| 8k | 14.9 |
| 16k | 15.6 |
| 30k | 17.4 |
| 60k | 20.4 |
| 110k | 25.3 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 2.43 |
| 2k | 3.97 |
| 8k | 10.0 |
| 16k | 18.8 |
| 30k | 34.0 |
| 60k | 67.6 |
| 110k | 127 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 28.5 |
| 2k | 28.5 |
| 8k | 28.5 |
| 16k | 28.5 |
| 30k | 28.5 |
| 60k | 28.5 |
| 110k | 28.5 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 384 |
| 2k | 380 |
| 8k | 355 |
| 16k | 358 |
| 30k | 297 |
| 60k | 276 |
| 110k | 219 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 64.2 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 67.1 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 0.369 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 0.388 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 14.9 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (32 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 28.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
