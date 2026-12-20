# vLLM 0.35.0 FP8 (48 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 FP8 (48 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 FP8 (48 GiB) | `cascade3-vllm-fp8-48gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FP8 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 209 |
| 2k | 209 |
| 8k | 209 |
| 16k | 210 |
| 30k | 208 |
| 60k | 201 |
| 110k | 195 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 12,656 |
| 2k | 31,487 |
| 8k | 39,132 |
| 16k | 37,868 |
| 30k | 35,556 |
| 60k | 30,602 |
| 110k | 24,695 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 0.040 |
| 2k | 0.065 |
| 8k | 0.204 |
| 16k | 0.421 |
| 30k | 0.848 |
| 60k | 1.98 |
| 110k | 4.49 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 4.78 |
| 2k | 4.77 |
| 8k | 4.78 |
| 16k | 4.77 |
| 30k | 4.80 |
| 60k | 4.98 |
| 110k | 5.14 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 0.642 |
| 2k | 0.667 |
| 8k | 0.807 |
| 16k | 1.03 |
| 30k | 1.45 |
| 60k | 2.61 |
| 110k | 5.14 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 39.1 |
| 2k | 39.1 |
| 8k | 39.6 |
| 16k | 39.6 |
| 30k | 39.6 |
| 60k | 39.6 |
| 110k | 39.6 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 0.5k | 1,005 |
| 2k | 959 |
| 8k | 930 |
| 16k | 979 |
| 30k | 911 |
| 60k | 820 |
| 110k | 875 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 1 | 212 |
| 2 | 341 |
| 4 | 516 |
| 8 | 738 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 1 | 215 |
| 2 | 175 |
| 4 | 131 |
| 8 | 93.6 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 1 | 0.042 |
| 2 | 0.078 |
| 4 | 0.082 |
| 8 | 0.085 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 1 | 0.043 |
| 2 | 0.080 |
| 4 | 0.084 |
| 8 | 0.087 |

### TPOT (ms)

| Streams | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 1 | 4.65 |
| 2 | 5.70 |
| 4 | 7.61 |
| 8 | 10.7 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|
| 1 | 39.6 |
| 2 | 39.6 |
| 4 | 39.6 |
| 8 | 39.6 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
