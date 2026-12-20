# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM (48 GiB Blackwell GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, tier=48gib, quant=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 204 |
| 2k | 166 |
| 8k | 120 |
| 16k | 122 |
| 30k | 122 |
| 60k | 75.4 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 6,364 |
| 2k | 10,969 |
| 8k | 12,054 |
| 16k | 12,059 |
| 30k | 11,539 |
| 60k | 10,348 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 0.078 |
| 2k | 0.186 |
| 8k | 0.667 |
| 16k | 1.33 |
| 30k | 2.62 |
| 60k | 5.88 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 4.91 |
| 2k | 6.01 |
| 8k | 8.35 |
| 16k | 8.17 |
| 30k | 8.21 |
| 60k | 13.3 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 0.680 |
| 2k | 0.918 |
| 8k | 1.72 |
| 16k | 2.40 |
| 30k | 3.67 |
| 60k | 7.50 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 44.4 |
| 2k | 44.4 |
| 8k | 46.2 |
| 16k | 46.8 |
| 30k | 46.8 |
| 60k | 46.8 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 0.5k | 1,035 |
| 2k | 892 |
| 8k | 639 |
| 16k | 660 |
| 30k | 620 |
| 60k | 407 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 1 | 195 |
| 2 | 357 |
| 4 | 546 |
| 8 | 857 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 1 | 195 |
| 2 | 189 |
| 4 | 167 |
| 8 | 134 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 1 | 0.058 |
| 2 | 0.073 |
| 4 | 0.113 |
| 8 | 0.178 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 1 | 0.058 |
| 2 | 0.082 |
| 4 | 0.116 |
| 8 | 0.180 |

### TPOT (ms)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 1 | 5.13 |
| 2 | 5.31 |
| 4 | 5.98 |
| 8 | 7.47 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 (NVFP4+DF2, 48 GiB, BF16 KV) |
|---|---|
| 1 | 46.8 |
| 2 | 46.8 |
| 4 | 46.8 |
| 8 | 46.8 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
