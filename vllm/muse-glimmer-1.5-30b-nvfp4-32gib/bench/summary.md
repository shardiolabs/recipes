# vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) | `muse-glimmer-15-30b-vllm-32gib` | 2026-12-19 | keystone=0.5.0, engine=vllm-pr75696, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 222 |
| 2k | 204 |
| 8k | 174 |
| 16k | 158 |
| 30k | 151 |
| 60k | 157 |

### Prompt processing (tok/s, higher is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 5,062 |
| 2k | 8,635 |
| 8k | 9,550 |
| 16k | 9,297 |
| 30k | 8,664 |
| 60k | 7,399 |

### Time to first token (s, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 0.097 |
| 2k | 0.234 |
| 8k | 0.836 |
| 16k | 1.72 |
| 30k | 3.48 |
| 60k | 8.20 |

### Time per output token (ms, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 4.51 |
| 2k | 4.90 |
| 8k | 5.73 |
| 16k | 6.35 |
| 30k | 6.61 |
| 60k | 6.36 |

### Total time (s, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 0.669 |
| 2k | 0.857 |
| 8k | 1.57 |
| 16k | 2.53 |
| 30k | 4.32 |
| 60k | 8.97 |

### Peak memory (GiB, lower is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 28.3 |
| 2k | 28.3 |
| 8k | 28.3 |
| 16k | 28.3 |
| 30k | 28.3 |
| 60k | 28.3 |

### Output bytes per second (B/s, higher is better)

| Context | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 0.5k | 1,147 |
| 2k | 952 |
| 8k | 846 |
| 16k | 809 |
| 30k | 797 |
| 60k | 814 |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 1 | 200 |
| 2 | 371 |
| 4 | 537 |
| 8 | 790 |

### Per stream (tok/s)

| Streams | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 1 | 205 |
| 2 | 207 |
| 4 | 164 |
| 8 | 122 |

### TTFT p50 (s)

| Streams | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 1 | 0.072 |
| 2 | 0.100 |
| 4 | 0.152 |
| 8 | 0.238 |

### TTFT p95 (s)

| Streams | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 1 | 0.072 |
| 2 | 0.108 |
| 4 | 0.156 |
| 8 | 0.239 |

### TPOT (ms)

| Streams | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 1 | 4.87 |
| 2 | 4.82 |
| 4 | 6.10 |
| 8 | 8.21 |

### Peak memory (GiB)

| Streams | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|
| 1 | 28.3 |
| 2 | 28.3 |
| 4 | 28.3 |
| 8 | 28.3 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
