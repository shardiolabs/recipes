# llama.cpp Q5_0_XL (32 GiB) vs SGLang 1.0.1 NVFP4 (32 GiB) vs vLLM 0.35.0 NVFP4 (32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q5_0_XL (32 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q5_0_XL (32 GiB) | `cascade3-llamacpp-32gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-Q5_0_XL |
| SGLang 1.0.1 NVFP4 (32 GiB) | `cascade3-sglang-nvfp4-32gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |
| vLLM 0.35.0 NVFP4 (32 GiB) | `cascade3-vllm-nvfp4-32gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 294 | 254 (-13.6%) | 229 (-22.1%) |
| 2k | 292 | 248 (-15.0%) | 229 (-21.4%) |
| 8k | 283 | 226 (-19.9%) | 230 (-18.5%) |
| 16k | 277 | 203 (-26.5%) | 228 (-17.6%) |
| 30k | 261 | 172 (-34.0%) | 229 (-12.2%) |
| 60k | – | 129 | 222 |
| 110k | – | 92.0 | 213 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 7,254 | 16,584 (+128.6%) | 13,209 (+82.1%) |
| 2k | 10,628 | 39,139 (+268.3%) | 41,350 (+289.1%) |
| 8k | 12,848 | 52,758 (+310.6%) | 53,234 (+314.3%) |
| 16k | 13,198 | 46,152 (+249.7%) | 50,292 (+281.1%) |
| 30k | 13,151 | 36,808 (+179.9%) | 46,146 (+250.9%) |
| 60k | – | 25,044 | 38,392 |
| 110k | – | 16,440 | 29,651 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 0.070 | 0.030 (-56.3%) | 0.039 (-44.4%) |
| 2k | 0.189 | 0.051 (-72.9%) | 0.049 (-73.9%) |
| 8k | 0.625 | 0.151 (-75.9%) | 0.150 (-76.0%) |
| 16k | 1.21 | 0.347 (-71.4%) | 0.318 (-73.8%) |
| 30k | 2.30 | 0.819 (-64.3%) | 0.655 (-71.5%) |
| 60k | – | 2.42 | 1.57 |
| 110k | – | 6.73 | 3.74 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 3.40 | 3.94 (+15.8%) | 4.37 (+28.4%) |
| 2k | 3.43 | 4.03 (+17.7%) | 4.36 (+27.3%) |
| 8k | 3.54 | 4.42 (+24.8%) | 4.34 (+22.7%) |
| 16k | 3.62 | 4.92 (+36.0%) | 4.39 (+21.3%) |
| 30k | 3.84 | 5.81 (+51.5%) | 4.37 (+13.9%) |
| 60k | – | 7.75 | 4.51 |
| 110k | – | 10.9 | 4.70 |

### Total time (s, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 0.502 | 0.531 (+5.9%) | 0.589 (+17.4%) |
| 2k | 0.626 | 0.563 (-10.0%) | 0.600 (-4.2%) |
| 8k | 1.08 | 0.712 (-33.8%) | 0.701 (-34.8%) |
| 16k | 1.67 | 0.971 (-41.9%) | 0.870 (-47.9%) |
| 30k | 2.78 | 1.56 (-44.0%) | 1.21 (-56.5%) |
| 60k | – | 3.41 | 2.15 |
| 110k | – | 8.11 | 4.34 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 25.5 | 28.9 (+13.2%) | 26.6 (+4.5%) |
| 2k | 25.5 | 28.9 (+13.2%) | 26.6 (+4.5%) |
| 8k | 25.5 | 28.9 (+13.2%) | 27.2 (+6.5%) |
| 16k | 25.5 | 28.9 (+13.2%) | 27.2 (+6.5%) |
| 30k | 25.5 | 28.9 (+13.2%) | 27.2 (+6.5%) |
| 60k | – | 28.9 | 27.2 |
| 110k | – | 28.9 | 27.2 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 0.5k | 1,450 | 1,178 (-18.8%) | 1,052 (-27.4%) |
| 2k | 1,417 | 951 (-32.9%) | 1,013 (-28.5%) |
| 8k | 1,350 | 1,007 (-25.4%) | 989 (-26.8%) |
| 16k | 1,396 | 937 (-32.9%) | 1,064 (-23.8%) |
| 30k | 1,210 | 826 (-31.7%) | 1,052 (-13.1%) |
| 60k | – | 604 | 1,055 |
| 110k | – | 453 | 1,026 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 1 | 293 | 256 (-12.5%) | 234 (-20.3%) |
| 2 | 438 | 406 (-7.2%) | 385 (-12.0%) |
| 4 | 586 | 663 (+13.2%) | 637 (+8.7%) |
| 8 | – | 1,075 | 967 |

### Per stream (tok/s)

| Streams | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 1 | 300 | 259 (-13.8%) | 238 (-20.9%) |
| 2 | 226 | 207 (-8.6%) | 198 (-12.3%) |
| 4 | 154 | 168 (+9.0%) | 163 (+6.1%) |
| 8 | – | 136 | 123 |

### TTFT p50 (s)

| Streams | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 1 | 0.046 | 0.024 (-48.4%) | 0.041 (-11.7%) |
| 2 | 0.077 | 0.039 (-49.4%) | 0.077 (-0.2%) |
| 4 | 0.169 | 0.043 (-74.6%) | 0.082 (-51.3%) |
| 8 | – | 0.050 | 0.088 |

### TTFT p95 (s)

| Streams | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 1 | 0.046 | 0.024 (-48.0%) | 0.043 (-6.1%) |
| 2 | 0.082 | 0.047 (-43.0%) | 0.079 (-3.0%) |
| 4 | 0.176 | 0.044 (-74.8%) | 0.084 (-52.2%) |
| 8 | – | 0.051 | 0.092 |

### TPOT (ms)

| Streams | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 1 | 3.33 | 3.86 (+16.0%) | 4.21 (+26.4%) |
| 2 | 4.43 | 4.84 (+9.4%) | 5.05 (+14.0%) |
| 4 | 6.50 | 5.96 (-8.3%) | 6.13 (-5.7%) |
| 8 | – | 7.36 | 8.11 |

### Peak memory (GiB)

| Streams | llama.cpp Q5_0_XL (32 GiB) | SGLang 1.0.1 NVFP4 (32 GiB) | vLLM 0.35.0 NVFP4 (32 GiB) |
|---|---|---|---|
| 1 | 25.5 | 28.9 (+13.2%) | 27.2 (+6.5%) |
| 2 | 25.5 | 28.9 (+13.2%) | 27.2 (+6.5%) |
| 4 | 25.5 | 28.9 (+13.2%) | 27.2 (+6.5%) |
| 8 | – | 28.9 | 27.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
