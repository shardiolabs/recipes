# Muse-Glimmer-1.5-30B - 24 GiB tier (llama.cpp vs SGLang vs vLLM)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | `muse-glimmer-15-30b-llamacpp-24gib` | 2026-12-18 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | `muse-glimmer-15-30b-sglang-24gib` | 2026-12-19 | keystone=0.5.0-direct, engine=sglang-pr59492, gpu=RTX-5090-32GB |
| vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) | `muse-glimmer-15-30b-vllm-24gib` | 2026-12-19 | keystone=0.5.0, engine=vllm-pr75696, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 175 | 170 (-3.3%) | 221 (+26.2%) |
| 2k | 162 | 176 (+8.2%) | 209 (+28.7%) |
| 8k | 153 | 156 (+1.7%) | 182 (+19.1%) |
| 16k | 144 | 129 (-10.3%) | 179 (+24.6%) |
| 30k | 147 | 150 (+1.9%) | 168 (+14.0%) |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 2,535 | 3,784 (+49.2%) | 5,208 (+105.4%) |
| 2k | 3,238 | 4,174 (+28.9%) | 8,699 (+168.7%) |
| 8k | 3,954 | 4,052 (+2.5%) | 9,685 (+144.9%) |
| 16k | 4,196 | 3,931 (-6.3%) | 9,375 (+123.4%) |
| 30k | 4,149 | 3,810 (-8.2%) | 8,660 (+108.7%) |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 0.196 | 0.129 (-34.3%) | 0.094 (-51.9%) |
| 2k | 0.624 | 0.490 (-21.6%) | 0.233 (-62.7%) |
| 8k | 2.02 | 1.97 (-2.1%) | 0.835 (-58.6%) |
| 16k | 3.83 | 4.07 (+6.3%) | 1.71 (-55.4%) |
| 30k | 7.26 | 7.93 (+9.2%) | 3.48 (-52.0%) |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 5.70 | 5.90 (+3.5%) | 4.52 (-20.7%) |
| 2k | 6.15 | 5.69 (-7.6%) | 4.78 (-22.3%) |
| 8k | 6.53 | 6.42 (-1.7%) | 5.48 (-16.0%) |
| 16k | 6.94 | 7.74 (+11.5%) | 5.57 (-19.7%) |
| 30k | 6.78 | 6.66 (-1.9%) | 5.95 (-12.3%) |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 0.920 | 0.873 (-5.1%) | 0.669 (-27.4%) |
| 2k | 1.42 | 1.22 (-14.2%) | 0.902 (-36.4%) |
| 8k | 2.86 | 2.79 (-2.3%) | 1.52 (-46.9%) |
| 16k | 4.71 | 5.05 (+7.1%) | 2.44 (-48.3%) |
| 30k | 8.21 | 8.78 (+7.0%) | 4.24 (-48.4%) |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |
| 2k | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |
| 8k | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |
| 16k | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |
| 30k | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 0.5k | 884 | 877 (-0.8%) | 1,143 (+29.3%) |
| 2k | 820 | 879 (+7.2%) | 1,100 (+34.2%) |
| 8k | 788 | 784 (-0.5%) | 942 (+19.5%) |
| 16k | 723 | 696 (-3.8%) | 938 (+29.6%) |
| 30k | 781 | 760 (-2.6%) | 854 (+9.4%) |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 173 | 176 (+1.5%) | 199 (+15.0%) |
| 2 | 282 | 302 (+7.0%) | 351 (+24.6%) |
| 4 | 196 | 393 (+101.1%) | 551 (+181.8%) |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 181 | 179 (-1.2%) | 205 (+13.5%) |
| 2 | 149 | 157 (+5.6%) | 187 (+25.6%) |
| 4 | 55.7 | 118 (+111.3%) | 154 (+176.5%) |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 0.137 | 0.058 (-57.8%) | 0.086 (-37.4%) |
| 2 | 0.160 | 0.056 (-64.8%) | 0.128 (-20.0%) |
| 4 | 0.206 | 0.083 (-60.0%) | 0.160 (-22.3%) |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 0.143 | 0.058 (-59.2%) | 0.092 (-35.9%) |
| 2 | 0.207 | 0.080 (-61.2%) | 0.137 (-33.7%) |
| 4 | 0.229 | 0.083 (-63.7%) | 0.167 (-27.0%) |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 5.52 | 5.59 (+1.2%) | 4.87 (-11.9%) |
| 2 | 6.72 | 6.36 (-5.3%) | 5.35 (-20.4%) |
| 4 | 18.0 | 8.52 (-52.6%) | 6.50 (-63.8%) |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 15.2% | – | – |
| 2 | 15.9% | – | – |
| 4 | 15.5% | – | – |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | SGLang NVFP4 + DFlash-2 (24 GiB, BF16 KV, C4) | vLLM NVFP4 + DFlash-2 (24 GiB, nvfp4_swa_fp8 KV, C4) |
|---|---|---|---|
| 1 | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |
| 2 | 21.0 | 23.4 (+11.1%) | 22.4 (+6.6%) |
| 4 | 21.0 | 23.4 (+11.1%) | 22.4 (+6.5%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
