# vLLM 0.35.0 BF16 (80+ GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 BF16 (80+ GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 BF16 (80+ GiB) | `cascade3-vllm-bf16-80gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 172 |
| 2k | 172 |
| 8k | 173 |
| 16k | 171 |
| 30k | 171 |
| 60k | 166 |
| 110k | 161 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 9,218 |
| 2k | 23,395 |
| 8k | 31,235 |
| 16k | 30,047 |
| 30k | 28,819 |
| 60k | 25,397 |
| 110k | 21,215 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 0.054 |
| 2k | 0.087 |
| 8k | 0.256 |
| 16k | 0.532 |
| 30k | 1.05 |
| 60k | 2.38 |
| 110k | 5.22 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 5.82 |
| 2k | 5.82 |
| 8k | 5.78 |
| 16k | 5.86 |
| 30k | 5.86 |
| 60k | 6.03 |
| 110k | 6.20 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 0.787 |
| 2k | 0.821 |
| 8k | 0.990 |
| 16k | 1.27 |
| 30k | 1.79 |
| 60k | 3.15 |
| 110k | 6.01 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 69.8 |
| 2k | 69.8 |
| 8k | 70.2 |
| 16k | 70.2 |
| 30k | 70.2 |
| 60k | 70.2 |
| 110k | 70.2 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 0.5k | 795 |
| 2k | 844 |
| 8k | 777 |
| 16k | 842 |
| 30k | 831 |
| 60k | 663 |
| 110k | 738 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 1 | 173 |
| 2 | 260 |
| 4 | 363 |
| 8 | 481 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 1 | 175 |
| 2 | 132 |
| 4 | 91.8 |
| 8 | 60.7 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 1 | 0.039 |
| 2 | 0.069 |
| 4 | 0.082 |
| 8 | 0.096 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 1 | 0.040 |
| 2 | 0.073 |
| 4 | 0.083 |
| 8 | 0.097 |

### TPOT (ms)

| Streams | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 1 | 5.70 |
| 2 | 7.57 |
| 4 | 10.9 |
| 8 | 16.5 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 BF16 (80+ GiB) |
|---|---|
| 1 | 70.2 |
| 2 | 70.2 |
| 4 | 70.2 |
| 8 | 70.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
