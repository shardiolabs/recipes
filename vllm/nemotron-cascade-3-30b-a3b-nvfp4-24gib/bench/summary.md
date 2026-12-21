# vLLM 0.35.0 NVFP4 (24 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 NVFP4 (24 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 NVFP4 (24 GiB) | `cascade3-vllm-nvfp4-24gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 228 |
| 2k | 228 |
| 8k | 227 |
| 16k | 227 |
| 30k | 228 |
| 60k | 224 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 12,892 |
| 2k | 40,711 |
| 8k | 53,516 |
| 16k | 50,768 |
| 30k | 46,705 |
| 60k | 38,444 |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 0.039 |
| 2k | 0.050 |
| 8k | 0.149 |
| 16k | 0.315 |
| 30k | 0.646 |
| 60k | 1.58 |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 4.39 |
| 2k | 4.39 |
| 8k | 4.40 |
| 16k | 4.40 |
| 30k | 4.39 |
| 60k | 4.47 |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 0.592 |
| 2k | 0.603 |
| 8k | 0.703 |
| 16k | 0.869 |
| 30k | 1.20 |
| 60k | 2.14 |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 23.6 |
| 2k | 23.6 |
| 8k | 24.1 |
| 16k | 24.1 |
| 30k | 24.1 |
| 60k | 24.1 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 1,038 |
| 2k | 1,048 |
| 8k | 839 |
| 16k | 1,080 |
| 30k | 1,165 |
| 60k | 1,071 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 1 | 229 |
| 2 | 381 |
| 4 | 637 |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 1 | 233 |
| 2 | 196 |
| 4 | 163 |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 1 | 0.041 |
| 2 | 0.076 |
| 4 | 0.078 |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 1 | 0.041 |
| 2 | 0.077 |
| 4 | 0.079 |

### TPOT (ms)

| Streams | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 1 | 4.30 |
| 2 | 5.10 |
| 4 | 6.13 |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|
| 1 | 24.1 |
| 2 | 24.1 |
| 4 | 24.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
