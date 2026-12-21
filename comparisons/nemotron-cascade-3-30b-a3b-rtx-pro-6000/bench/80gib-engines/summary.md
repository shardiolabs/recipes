# SGLang 1.0.1 BF16 (80+ GiB) vs vLLM 0.35.0 BF16 (80+ GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang 1.0.1 BF16 (80+ GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang 1.0.1 BF16 (80+ GiB) | `cascade3-sglang-bf16-80gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=BF16 |
| vLLM 0.35.0 BF16 (80+ GiB) | `cascade3-vllm-bf16-80gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 179 | 172 (-3.9%) |
| 2k | 175 | 172 (-2.1%) |
| 8k | 165 | 173 (+4.9%) |
| 16k | 153 | 171 (+11.6%) |
| 30k | 134 | 171 (+27.2%) |
| 60k | 107 | 166 (+55.0%) |
| 110k | 79.8 | 161 (+102.1%) |

### Prompt processing (tok/s, higher is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 9,331 | 9,218 (-1.2%) |
| 2k | 24,620 | 23,395 (-5.0%) |
| 8k | 37,357 | 31,235 (-16.4%) |
| 16k | 33,984 | 30,047 (-11.6%) |
| 30k | 28,689 | 28,819 (+0.5%) |
| 60k | 21,048 | 25,397 (+20.7%) |
| 110k | 14,615 | 21,215 (+45.2%) |

### Time to first token (s, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 0.054 | 0.054 (-1.0%) |
| 2k | 0.081 | 0.087 (+6.8%) |
| 8k | 0.214 | 0.256 (+19.7%) |
| 16k | 0.470 | 0.532 (+13.2%) |
| 30k | 1.05 | 1.05 (-0.3%) |
| 60k | 2.88 | 2.38 (-17.1%) |
| 110k | 7.58 | 5.22 (-31.1%) |

### Time per output token (ms, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 5.59 | 5.82 (+4.1%) |
| 2k | 5.70 | 5.82 (+2.1%) |
| 8k | 6.07 | 5.78 (-4.7%) |
| 16k | 6.54 | 5.86 (-10.4%) |
| 30k | 7.46 | 5.86 (-21.4%) |
| 60k | 9.35 | 6.03 (-35.5%) |
| 110k | 12.5 | 6.20 (-50.5%) |

### Total time (s, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 0.765 | 0.787 (+3.0%) |
| 2k | 0.805 | 0.821 (+2.0%) |
| 8k | 0.984 | 0.990 (+0.6%) |
| 16k | 1.30 | 1.27 (-2.3%) |
| 30k | 2.00 | 1.79 (-10.6%) |
| 60k | 4.07 | 3.15 (-22.6%) |
| 110k | 9.16 | 6.01 (-34.4%) |

### Peak memory (GiB, lower is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 69.9 | 69.8 (-0.2%) |
| 2k | 69.9 | 69.8 (-0.2%) |
| 8k | 69.9 | 70.2 (+0.4%) |
| 16k | 69.9 | 70.2 (+0.4%) |
| 30k | 69.9 | 70.2 (+0.4%) |
| 60k | 69.9 | 70.2 (+0.4%) |
| 110k | 69.9 | 70.2 (+0.4%) |

### Output bytes per second (B/s, higher is better)

| Context | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 0.5k | 861 | 795 (-7.7%) |
| 2k | 772 | 844 (+9.3%) |
| 8k | 731 | 777 (+6.4%) |
| 16k | 752 | 842 (+11.9%) |
| 30k | 624 | 831 (+33.1%) |
| 60k | 435 | 663 (+52.2%) |
| 110k | 355 | 738 (+107.7%) |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 1 | 178 | 173 (-2.9%) |
| 2 | 256 | 260 (+1.3%) |
| 4 | 360 | 363 (+0.8%) |
| 8 | 489 | 481 (-1.8%) |

### Per stream (tok/s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 1 | 181 | 175 (-3.0%) |
| 2 | 130 | 132 (+1.4%) |
| 4 | 90.9 | 91.8 (+0.9%) |
| 8 | 61.7 | 60.7 (-1.7%) |

### TTFT p50 (s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 1 | 0.040 | 0.039 (-0.9%) |
| 2 | 0.057 | 0.069 (+21.0%) |
| 4 | 0.083 | 0.082 (-1.5%) |
| 8 | 0.090 | 0.096 (+6.4%) |

### TTFT p95 (s)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 1 | 0.040 | 0.040 (-0.5%) |
| 2 | 0.074 | 0.073 (-1.4%) |
| 4 | 0.084 | 0.083 (-1.1%) |
| 8 | 0.091 | 0.097 (+5.6%) |

### TPOT (ms)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 1 | 5.53 | 5.70 (+3.1%) |
| 2 | 7.67 | 7.57 (-1.3%) |
| 4 | 11.0 | 10.9 (-0.9%) |
| 8 | 16.2 | 16.5 (+1.7%) |

### Peak memory (GiB)

| Streams | SGLang 1.0.1 BF16 (80+ GiB) | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|---|
| 1 | 69.9 | 70.2 (+0.4%) |
| 2 | 69.9 | 70.2 (+0.4%) |
| 4 | 69.9 | 70.2 (+0.4%) |
| 8 | 69.9 | 70.2 (+0.4%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
