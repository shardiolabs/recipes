# Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) | `hy41-flash-iq2xxs-12gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-9835ebd, gpu=NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 23.1 |
| 2k | 23.4 |
| 8k | 23.1 |
| 16k | 23.0 |
| 30k | 23.3 |
| 60k | 20.5 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 327 |
| 2k | 405 |
| 8k | 435 |
| 16k | 440 |
| 30k | 444 |
| 60k | 443 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 1.54 |
| 2k | 4.94 |
| 8k | 18.4 |
| 16k | 36.5 |
| 30k | 67.7 |
| 60k | 137 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 43.3 |
| 2k | 42.8 |
| 8k | 43.3 |
| 16k | 43.4 |
| 30k | 43.0 |
| 60k | 48.9 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 7.05 |
| 2k | 10.4 |
| 8k | 23.9 |
| 16k | 42.0 |
| 30k | 73.2 |
| 60k | 143 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 11.0 |
| 2k | 11.0 |
| 8k | 11.0 |
| 16k | 11.0 |
| 30k | 11.0 |
| 60k | 11.0 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 0.5k | 118 |
| 2k | 122 |
| 8k | 121 |
| 16k | 114 |
| 30k | 107 |
| 60k | 108 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 21.9 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 22.8 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 0.966 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 1.01 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 43.8 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ2_XXS (12 GiB MoE-cache, 1x64k) |
|---|---|
| 1 | 11.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
