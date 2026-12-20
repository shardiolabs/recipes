# SGLang 1.0.1 FP8 (48 GiB) vs vLLM 0.35.0 FP8 (48 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang 1.0.1 FP8 (48 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang 1.0.1 FP8 (48 GiB) | `cascade3-sglang-fp8-48gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FP8 |
| vLLM 0.35.0 FP8 (48 GiB) | `cascade3-vllm-fp8-48gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FP8 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 231 | 209 (-9.6%) |
| 2k | 225 | 209 (-6.9%) |
| 8k | 207 | 209 (+1.1%) |
| 16k | 189 | 210 (+11.1%) |
| 30k | 161 | 208 (+29.5%) |
| 60k | 123 | 201 (+63.0%) |
| 110k | 88.9 | 195 (+118.8%) |

### Prompt processing (tok/s, higher is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 13,619 | 12,656 (-7.1%) |
| 2k | 33,091 | 31,487 (-4.8%) |
| 8k | 45,656 | 39,132 (-14.3%) |
| 16k | 40,526 | 37,868 (-6.6%) |
| 30k | 33,384 | 35,556 (+6.5%) |
| 60k | 23,404 | 30,602 (+30.8%) |
| 110k | 15,689 | 24,695 (+57.4%) |

### Time to first token (s, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 0.036 | 0.040 (+11.9%) |
| 2k | 0.061 | 0.065 (+6.2%) |
| 8k | 0.175 | 0.204 (+16.7%) |
| 16k | 0.394 | 0.421 (+6.9%) |
| 30k | 0.903 | 0.848 (-6.1%) |
| 60k | 2.59 | 1.98 (-23.7%) |
| 110k | 7.06 | 4.49 (-36.4%) |

### Time per output token (ms, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 4.32 | 4.78 (+10.6%) |
| 2k | 4.45 | 4.77 (+7.4%) |
| 8k | 4.83 | 4.78 (-1.1%) |
| 16k | 5.30 | 4.77 (-10.0%) |
| 30k | 6.21 | 4.80 (-22.8%) |
| 60k | 8.11 | 4.98 (-38.7%) |
| 110k | 11.2 | 5.14 (-54.3%) |

### Total time (s, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 0.586 | 0.642 (+9.7%) |
| 2k | 0.626 | 0.667 (+6.6%) |
| 8k | 0.789 | 0.807 (+2.3%) |
| 16k | 1.07 | 1.03 (-3.9%) |
| 30k | 1.69 | 1.45 (-14.2%) |
| 60k | 3.62 | 2.61 (-28.1%) |
| 110k | 8.49 | 5.14 (-39.4%) |

### Peak memory (GiB, lower is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 41.4 | 39.1 (-5.5%) |
| 2k | 41.4 | 39.1 (-5.5%) |
| 8k | 41.4 | 39.6 (-4.3%) |
| 16k | 41.4 | 39.6 (-4.3%) |
| 30k | 41.4 | 39.6 (-4.3%) |
| 60k | 41.4 | 39.6 (-4.3%) |
| 110k | 41.4 | 39.6 (-4.3%) |

### Output bytes per second (B/s, higher is better)

| Context | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 0.5k | 1,072 | 1,005 (-6.3%) |
| 2k | 1,066 | 959 (-10.0%) |
| 8k | 957 | 930 (-2.7%) |
| 16k | 907 | 979 (+7.9%) |
| 30k | 754 | 911 (+20.8%) |
| 60k | 561 | 820 (+46.2%) |
| 110k | 447 | 875 (+95.5%) |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 1 | 231 | 212 (-8.2%) |
| 2 | 346 | 341 (-1.4%) |
| 4 | 527 | 516 (-2.2%) |
| 8 | 796 | 738 (-7.3%) |

### Per stream (tok/s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 1 | 233 | 215 (-7.8%) |
| 2 | 175 | 175 (+0.0%) |
| 4 | 133 | 131 (-1.4%) |
| 8 | 100 | 93.6 (-6.9%) |

### TTFT p50 (s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 1 | 0.027 | 0.042 (+54.5%) |
| 2 | 0.043 | 0.078 (+81.1%) |
| 4 | 0.053 | 0.082 (+55.1%) |
| 8 | 0.059 | 0.085 (+44.1%) |

### TTFT p95 (s)

| Streams | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 1 | 0.029 | 0.043 (+49.8%) |
| 2 | 0.046 | 0.080 (+74.6%) |
| 4 | 0.054 | 0.084 (+54.6%) |
| 8 | 0.060 | 0.087 (+43.8%) |

### TPOT (ms)

| Streams | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 1 | 4.29 | 4.65 (+8.4%) |
| 2 | 5.70 | 5.70 (-0.0%) |
| 4 | 7.50 | 7.61 (+1.5%) |
| 8 | 9.95 | 10.7 (+7.4%) |

### Peak memory (GiB)

| Streams | SGLang 1.0.1 FP8 (48 GiB) | vLLM 0.35.0 FP8 (48 GiB) |
|---|---|---|
| 1 | 41.4 | 39.6 (-4.3%) |
| 2 | 41.4 | 39.6 (-4.3%) |
| 4 | 41.4 | 39.6 (-4.3%) |
| 8 | 41.4 | 39.6 (-4.4%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
