# vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) | `muse-glimmer-15-30b-vllm-24gib` | 2026-12-19 | keystone=0.5.0, engine=vllm-pr75696, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 221 |
| 2k | 209 |
| 8k | 182 |
| 16k | 179 |
| 30k | 168 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 5,208 |
| 2k | 8,699 |
| 8k | 9,685 |
| 16k | 9,375 |
| 30k | 8,660 |

### Time to first token (s, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 0.094 |
| 2k | 0.233 |
| 8k | 0.835 |
| 16k | 1.71 |
| 30k | 3.48 |

### Time per output token (ms, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 4.52 |
| 2k | 4.78 |
| 8k | 5.48 |
| 16k | 5.57 |
| 30k | 5.95 |

### Total time (s, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 0.669 |
| 2k | 0.902 |
| 8k | 1.52 |
| 16k | 2.44 |
| 30k | 4.24 |

### Peak memory (GiB, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 22.4 |
| 2k | 22.4 |
| 8k | 22.4 |
| 16k | 22.4 |
| 30k | 22.4 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 0.5k | 1,143 |
| 2k | 1,100 |
| 8k | 942 |
| 16k | 938 |
| 30k | 854 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 1 | 199 |
| 2 | 351 |
| 4 | 551 |

### Per stream (tok/s)

| Streams | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 1 | 205 |
| 2 | 187 |
| 4 | 154 |

### TTFT p50 (s)

| Streams | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 1 | 0.086 |
| 2 | 0.128 |
| 4 | 0.160 |

### TTFT p95 (s)

| Streams | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 1 | 0.092 |
| 2 | 0.137 |
| 4 | 0.167 |

### TPOT (ms)

| Streams | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 1 | 4.87 |
| 2 | 5.35 |
| 4 | 6.50 |

### Peak memory (GiB)

| Streams | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|
| 1 | 22.4 |
| 2 | 22.4 |
| 4 | 22.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
