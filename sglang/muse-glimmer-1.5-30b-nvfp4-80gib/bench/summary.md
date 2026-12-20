# Muse-Glimmer-1.5-30B NVFP4 + Vision + DFlash-2 on SGLang (80+ GiB Blackwell GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=sglang-fe4a794a, gpu=RTX-PRO-6000-Blackwell-96GB, tier=80gib, quant=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 154 |
| 2k | 156 |
| 8k | 136 |
| 16k | 122 |
| 30k | 135 |
| 60k | 134 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 4,658 |
| 2k | 5,836 |
| 8k | 6,139 |
| 16k | 6,001 |
| 30k | 5,911 |
| 60k | 5,575 |

### Time to first token (s, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 0.107 |
| 2k | 0.352 |
| 8k | 1.30 |
| 16k | 2.67 |
| 30k | 5.12 |
| 60k | 10.9 |

### Time per output token (ms, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 6.48 |
| 2k | 6.40 |
| 8k | 7.33 |
| 16k | 8.22 |
| 30k | 7.42 |
| 60k | 7.44 |

### Total time (s, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 0.890 |
| 2k | 1.13 |
| 8k | 2.22 |
| 16k | 3.72 |
| 30k | 6.05 |
| 60k | 11.8 |

### Peak memory (GiB, lower is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 77.7 |
| 2k | 77.7 |
| 8k | 79.5 |
| 16k | 80.1 |
| 30k | 80.1 |
| 60k | 80.1 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 0.5k | 826 |
| 2k | 838 |
| 8k | 722 |
| 16k | 662 |
| 30k | 725 |
| 60k | 708 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 1 | 154 |
| 2 | 274 |
| 4 | 404 |
| 8 | 555 |

### Per stream (tok/s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 1 | 154 |
| 2 | 143 |
| 4 | 111 |
| 8 | 81.7 |

### TTFT p50 (s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 1 | 0.058 |
| 2 | 0.067 |
| 4 | 0.073 |
| 8 | 0.090 |

### TTFT p95 (s)

| Streams | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 1 | 0.059 |
| 2 | 0.079 |
| 4 | 0.075 |
| 8 | 0.101 |

### TPOT (ms)

| Streams | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 1 | 6.50 |
| 2 | 7.00 |
| 4 | 9.02 |
| 8 | 12.2 |

### Peak memory (GiB)

| Streams | SGLang fe4a794a (NVFP4+DF2, 80 GiB, 262k) |
|---|---|
| 1 | 80.1 |
| 2 | 80.1 |
| 4 | 80.1 |
| 8 | 80.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
