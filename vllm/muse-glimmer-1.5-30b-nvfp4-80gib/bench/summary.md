# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM (80+ GiB Blackwell GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, tier=80gib, quant=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 204 |
| 2k | 166 |
| 8k | 119 |
| 16k | 122 |
| 30k | 122 |
| 60k | 75.5 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 6,682 |
| 2k | 11,074 |
| 8k | 12,037 |
| 16k | 12,088 |
| 30k | 11,551 |
| 60k | 10,353 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 0.075 |
| 2k | 0.182 |
| 8k | 0.665 |
| 16k | 1.32 |
| 30k | 2.62 |
| 60k | 5.84 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 4.91 |
| 2k | 6.04 |
| 8k | 8.38 |
| 16k | 8.17 |
| 30k | 8.21 |
| 60k | 13.2 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 0.669 |
| 2k | 0.920 |
| 8k | 1.72 |
| 16k | 2.38 |
| 30k | 3.65 |
| 60k | 7.51 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 74.7 |
| 2k | 74.7 |
| 8k | 76.6 |
| 16k | 77.2 |
| 30k | 77.2 |
| 60k | 77.2 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 0.5k | 1,034 |
| 2k | 888 |
| 8k | 636 |
| 16k | 660 |
| 30k | 621 |
| 60k | 407 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 1 | 195 |
| 2 | 352 |
| 4 | 554 |
| 8 | 793 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 1 | 195 |
| 2 | 204 |
| 4 | 177 |
| 8 | 134 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 1 | 0.056 |
| 2 | 0.076 |
| 4 | 0.114 |
| 8 | 0.186 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 1 | 0.057 |
| 2 | 0.079 |
| 4 | 0.120 |
| 8 | 0.201 |

### TPOT (ms)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 1 | 5.14 |
| 2 | 4.93 |
| 4 | 5.67 |
| 8 | 7.48 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 80 GiB, 262k BF16 KV) |
|---|---|
| 1 | 77.2 |
| 2 | 77.2 |
| 4 | 77.2 |
| 8 | 77.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
