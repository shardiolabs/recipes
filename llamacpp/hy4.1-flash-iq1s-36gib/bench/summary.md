# Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) | `hy41-flash-iq1s-36gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-9835ebd, gpu=NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 71.8 |
| 2k | 71.2 |
| 8k | 68.8 |
| 16k | 65.4 |
| 30k | 59.2 |
| 60k | 49.9 |
| 110k | 40.1 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 942 |
| 2k | 1,109 |
| 8k | 1,165 |
| 16k | 1,120 |
| 30k | 1,136 |
| 60k | 1,105 |
| 110k | 1,052 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 0.520 |
| 2k | 1.81 |
| 8k | 6.86 |
| 16k | 14.3 |
| 30k | 26.5 |
| 60k | 54.8 |
| 110k | 105 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 13.9 |
| 2k | 14.0 |
| 8k | 14.5 |
| 16k | 15.3 |
| 30k | 16.9 |
| 60k | 20.0 |
| 110k | 24.9 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 2.29 |
| 2k | 3.60 |
| 8k | 8.71 |
| 16k | 16.2 |
| 30k | 28.6 |
| 60k | 57.3 |
| 110k | 108 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 32.0 |
| 2k | 32.0 |
| 8k | 32.0 |
| 16k | 32.0 |
| 30k | 32.0 |
| 60k | 32.0 |
| 110k | 32.1 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 396 |
| 2k | 391 |
| 8k | 362 |
| 16k | 364 |
| 30k | 305 |
| 60k | 283 |
| 110k | 221 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 68.5 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 71.2 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 0.300 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 0.302 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 14.0 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (36 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 32.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
