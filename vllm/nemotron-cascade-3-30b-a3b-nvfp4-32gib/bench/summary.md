# vLLM 0.35.0 NVFP4 (32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 NVFP4 (32 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 NVFP4 (32 GiB) | `cascade3-vllm-nvfp4-32gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 229 |
| 2k | 229 |
| 8k | 230 |
| 16k | 228 |
| 30k | 229 |
| 60k | 222 |
| 110k | 213 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 13,209 |
| 2k | 41,350 |
| 8k | 53,234 |
| 16k | 50,292 |
| 30k | 46,146 |
| 60k | 38,392 |
| 110k | 29,651 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 0.039 |
| 2k | 0.049 |
| 8k | 0.150 |
| 16k | 0.318 |
| 30k | 0.655 |
| 60k | 1.57 |
| 110k | 3.74 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 4.37 |
| 2k | 4.36 |
| 8k | 4.34 |
| 16k | 4.39 |
| 30k | 4.37 |
| 60k | 4.51 |
| 110k | 4.70 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 0.589 |
| 2k | 0.600 |
| 8k | 0.701 |
| 16k | 0.870 |
| 30k | 1.21 |
| 60k | 2.15 |
| 110k | 4.34 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 26.6 |
| 2k | 26.6 |
| 8k | 27.2 |
| 16k | 27.2 |
| 30k | 27.2 |
| 60k | 27.2 |
| 110k | 27.2 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 0.5k | 1,052 |
| 2k | 1,013 |
| 8k | 989 |
| 16k | 1,064 |
| 30k | 1,052 |
| 60k | 1,055 |
| 110k | 1,026 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 1 | 234 |
| 2 | 385 |
| 4 | 637 |
| 8 | 967 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 1 | 238 |
| 2 | 198 |
| 4 | 163 |
| 8 | 123 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 1 | 0.041 |
| 2 | 0.077 |
| 4 | 0.082 |
| 8 | 0.088 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 1 | 0.043 |
| 2 | 0.079 |
| 4 | 0.084 |
| 8 | 0.092 |

### TPOT (ms)

| Streams | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 1 | 4.21 |
| 2 | 5.05 |
| 4 | 6.13 |
| 8 | 8.11 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|
| 1 | 27.2 |
| 2 | 27.2 |
| 4 | 27.2 |
| 8 | 27.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
