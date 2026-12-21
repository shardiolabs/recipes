# Muse-Glimmer-1.5-30B NVFP4 + Vision + DFlash-2 on SGLang (48 GiB Blackwell GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang fe4a794a (NVFP4+DF2, 48 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang fe4a794a (NVFP4+DF2, 48 GiB) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=sglang-fe4a794a, gpu=RTX-PRO-6000-Blackwell-96GB, tier=48gib, quant=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 154 |
| 2k | 164 |
| 8k | 135 |
| 16k | 124 |
| 30k | 132 |
| 60k | 123 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 4,673 |
| 2k | 5,893 |
| 8k | 6,119 |
| 16k | 6,057 |
| 30k | 5,897 |
| 60k | 5,560 |

### Time to first token (s, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 0.106 |
| 2k | 0.347 |
| 8k | 1.30 |
| 16k | 2.65 |
| 30k | 5.11 |
| 60k | 10.9 |

### Time per output token (ms, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 6.47 |
| 2k | 6.08 |
| 8k | 7.41 |
| 16k | 8.07 |
| 30k | 7.57 |
| 60k | 8.15 |

### Total time (s, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 0.890 |
| 2k | 1.09 |
| 8k | 2.23 |
| 16k | 3.67 |
| 30k | 6.08 |
| 60k | 11.9 |

### Peak memory (GiB, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 46.3 |
| 2k | 46.3 |
| 8k | 48.1 |
| 16k | 48.7 |
| 30k | 48.7 |
| 60k | 48.7 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 0.5k | 826 |
| 2k | 856 |
| 8k | 707 |
| 16k | 674 |
| 30k | 702 |
| 60k | 673 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 1 | 167 |
| 2 | 266 |
| 4 | 408 |
| 8 | 537 |

### Per stream (tok/s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 1 | 167 |
| 2 | 140 |
| 4 | 113 |
| 8 | 78.9 |

### TTFT p50 (s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 1 | 0.059 |
| 2 | 0.067 |
| 4 | 0.071 |
| 8 | 0.104 |

### TTFT p95 (s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 1 | 0.060 |
| 2 | 0.082 |
| 4 | 0.073 |
| 8 | 0.106 |

### TPOT (ms)

| Streams | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 1 | 5.99 |
| 2 | 7.14 |
| 4 | 8.82 |
| 8 | 12.7 |

### Peak memory (GiB)

| Streams | SGLang fe4a794a (NVFP4+DF2, 48 GiB) |
|---|---|
| 1 | 48.7 |
| 2 | 48.7 |
| 4 | 48.7 |
| 8 | 48.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
