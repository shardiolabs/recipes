# Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) | `hy41-flash-iq2xxs-24gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-b65472f, gpu=NVIDIA RTX PRO 4000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 24.8 |
| 2k | 24.7 |
| 8k | 24.0 |
| 16k | 23.2 |
| 30k | 22.7 |
| 60k | 19.2 |
| 110k | 15.8 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 211 |
| 2k | 253 |
| 8k | 265 |
| 16k | 248 |
| 30k | 264 |
| 60k | 263 |
| 110k | 253 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 2.40 |
| 2k | 7.91 |
| 8k | 30.5 |
| 16k | 64.3 |
| 30k | 114 |
| 60k | 229 |
| 110k | 437 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 40.3 |
| 2k | 40.5 |
| 8k | 41.6 |
| 16k | 43.2 |
| 30k | 44.0 |
| 60k | 52.1 |
| 110k | 63.2 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 7.57 |
| 2k | 13.1 |
| 8k | 35.7 |
| 16k | 69.8 |
| 30k | 120 |
| 60k | 236 |
| 110k | 445 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 20.3 |
| 2k | 20.3 |
| 8k | 20.3 |
| 16k | 20.3 |
| 30k | 20.3 |
| 60k | 20.3 |
| 110k | 20.3 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 0.5k | 127 |
| 2k | 129 |
| 8k | 127 |
| 16k | 119 |
| 30k | 113 |
| 60k | 101 |
| 110k | 78.6 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 23.9 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 25.2 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 1.20 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 1.40 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 39.7 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (24 GiB MoE-cache, 1x131k) |
|---|---|
| 1 | 20.3 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
