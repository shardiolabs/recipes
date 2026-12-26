# Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) | `hy41-flash-iq2xxs-16gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-b65472f, gpu=NVIDIA GeForce RTX 5060 Ti |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 15.8 |
| 2k | 15.5 |
| 8k | 14.8 |
| 16k | 13.9 |
| 30k | 13.3 |
| 60k | 11.0 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 166 |
| 2k | 198 |
| 8k | 198 |
| 16k | 191 |
| 30k | 192 |
| 60k | 182 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 3.03 |
| 2k | 10.3 |
| 8k | 40.1 |
| 16k | 83.7 |
| 30k | 158 |
| 60k | 331 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 63.3 |
| 2k | 64.6 |
| 8k | 67.3 |
| 16k | 71.9 |
| 30k | 75.2 |
| 60k | 91.1 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 11.1 |
| 2k | 18.5 |
| 8k | 48.8 |
| 16k | 93.0 |
| 30k | 167 |
| 60k | 342 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 13.2 |
| 2k | 13.2 |
| 8k | 13.2 |
| 16k | 13.2 |
| 30k | 13.2 |
| 60k | 13.2 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 76.7 |
| 2k | 80.7 |
| 8k | 78.2 |
| 16k | 68.7 |
| 30k | 66.4 |
| 60k | 55.0 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 13.1 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 13.8 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 1.96 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 2.12 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 72.4 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (16 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 13.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
