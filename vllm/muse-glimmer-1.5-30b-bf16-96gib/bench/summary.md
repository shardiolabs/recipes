# Muse-Glimmer-1.5-30B BF16 + DFlash-2 on vLLM (96 GiB GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, tier=96gib, quant=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 67.7 |
| 2k | 61.6 |
| 8k | 60.7 |
| 16k | 59.6 |
| 30k | 54.4 |
| 60k | 39.5 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 2,830 |
| 2k | 5,227 |
| 8k | 6,268 |
| 16k | 6,306 |
| 30k | 6,173 |
| 60k | 5,796 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 0.175 |
| 2k | 0.391 |
| 8k | 1.28 |
| 16k | 2.54 |
| 30k | 4.89 |
| 60k | 10.5 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 14.8 |
| 2k | 16.2 |
| 8k | 16.5 |
| 16k | 16.8 |
| 30k | 18.4 |
| 60k | 25.3 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 1.98 |
| 2k | 2.33 |
| 8k | 3.35 |
| 16k | 4.65 |
| 30k | 7.21 |
| 60k | 13.7 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 83.9 |
| 2k | 83.9 |
| 8k | 85.7 |
| 16k | 86.3 |
| 30k | 86.3 |
| 60k | 86.3 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 0.5k | 389 |
| 2k | 324 |
| 8k | 302 |
| 16k | 287 |
| 30k | 268 |
| 60k | 201 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 1 | 80.7 |
| 2 | 128 |
| 4 | 215 |
| 8 | 322 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 1 | 80.9 |
| 2 | 70.2 |
| 4 | 74.4 |
| 8 | 65.6 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 1 | 0.144 |
| 2 | 0.172 |
| 4 | 0.218 |
| 8 | 0.332 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 1 | 0.145 |
| 2 | 0.173 |
| 4 | 0.219 |
| 8 | 0.333 |

### TPOT (ms)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 1 | 12.4 |
| 2 | 14.3 |
| 4 | 13.5 |
| 8 | 15.3 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) |
|---|---|
| 1 | 86.3 |
| 2 | 86.3 |
| 4 | 86.3 |
| 8 | 86.3 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
