# llama.cpp Q5_0 (24 GiB) vs TensorFold 1.4.7 MLX-4bit (24 GiB) vs SGLang 1.0.1 NVFP4 (24 GiB) vs vLLM 0.35.0 NVFP4 (24 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q5_0 (24 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q5_0 (24 GiB) | `cascade3-llamacpp-24gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-Q5_0 |
| TensorFold 1.4.7 MLX-4bit (24 GiB) | `cascade3-tensorfold-24gib` | 2026-12-20 | keystone=0.5.0, engine=tensorfold-1.4.7, gpu=RTX-PRO-6000-Blackwell-96GB, precision=MLX-4bit |
| SGLang 1.0.1 NVFP4 (24 GiB) | `cascade3-sglang-nvfp4-24gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |
| vLLM 0.35.0 NVFP4 (24 GiB) | `cascade3-vllm-nvfp4-24gib` | 2026-12-20 | keystone=0.5.0, engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 308 | 302 (-1.7%) | 269 (-12.6%) | 228 (-25.9%) |
| 2k | 306 | 302 (-1.2%) | 262 (-14.3%) | 228 (-25.4%) |
| 8k | 297 | 297 (-0.0%) | 238 (-20.1%) | 227 (-23.5%) |
| 16k | 285 | 292 (+2.2%) | 212 (-25.7%) | 227 (-20.5%) |
| 30k | 268 | 282 (+5.3%) | 177 (-33.8%) | 228 (-15.0%) |
| 60k | – | – | 132 | 224 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 7,456 | 8,410 (+12.8%) | 10,165 (+36.3%) | 12,892 (+72.9%) |
| 2k | 11,093 | 20,144 (+81.6%) | 39,216 (+253.5%) | 40,711 (+267.0%) |
| 8k | 13,287 | 25,514 (+92.0%) | 53,846 (+305.3%) | 53,516 (+302.8%) |
| 16k | 13,586 | 25,505 (+87.7%) | 47,174 (+247.2%) | 50,768 (+273.7%) |
| 30k | 13,486 | 23,390 (+73.4%) | 37,292 (+176.5%) | 46,705 (+246.3%) |
| 60k | – | – | 25,303 | 38,444 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 0.067 | 0.060 (-11.1%) | 0.048 (-28.9%) | 0.039 (-42.0%) |
| 2k | 0.181 | 0.101 (-44.3%) | 0.052 (-71.4%) | 0.050 (-72.5%) |
| 8k | 0.602 | 0.312 (-48.2%) | 0.149 (-75.3%) | 0.149 (-75.2%) |
| 16k | 1.18 | 0.626 (-46.8%) | 0.339 (-71.2%) | 0.315 (-73.3%) |
| 30k | 2.24 | 1.29 (-42.4%) | 0.810 (-63.8%) | 0.646 (-71.1%) |
| 60k | – | – | 2.39 | 1.58 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 3.25 | 3.31 (+1.8%) | 3.72 (+14.4%) | 4.39 (+34.9%) |
| 2k | 3.27 | 3.31 (+1.2%) | 3.82 (+16.6%) | 4.39 (+34.1%) |
| 8k | 3.36 | 3.36 (+0.0%) | 4.21 (+25.2%) | 4.40 (+30.7%) |
| 16k | 3.50 | 3.43 (-2.1%) | 4.72 (+34.7%) | 4.40 (+25.7%) |
| 30k | 3.73 | 3.54 (-5.0%) | 5.64 (+51.1%) | 4.39 (+17.6%) |
| 60k | – | – | 7.59 | 4.47 |

### Total time (s, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 0.481 | 0.480 (-0.3%) | 0.520 (+8.1%) | 0.592 (+23.0%) |
| 2k | 0.598 | 0.522 (-12.7%) | 0.537 (-10.2%) | 0.603 (+0.8%) |
| 8k | 1.03 | 0.739 (-28.2%) | 0.683 (-33.6%) | 0.703 (-31.7%) |
| 16k | 1.62 | 1.06 (-34.5%) | 0.938 (-42.2%) | 0.869 (-46.4%) |
| 30k | 2.71 | 1.74 (-35.8%) | 1.53 (-43.6%) | 1.20 (-55.6%) |
| 60k | – | – | 3.36 | 2.14 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 23.6 (+2.4%) |
| 2k | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 23.6 (+2.4%) |
| 8k | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 24.1 (+4.5%) |
| 16k | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 24.1 (+4.5%) |
| 30k | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 24.1 (+4.5%) |
| 60k | – | – | 23.8 | 24.1 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 0.5k | 1,410 | 1,378 (-2.3%) | 1,205 (-14.6%) | 1,038 (-26.4%) |
| 2k | 1,405 | 1,351 (-3.8%) | 1,110 (-21.0%) | 1,048 (-25.4%) |
| 8k | 1,254 | 1,405 (+12.1%) | 972 (-22.5%) | 839 (-33.0%) |
| 16k | 1,350 | 1,282 (-5.1%) | 1,047 (-22.4%) | 1,080 (-20.0%) |
| 30k | 1,220 | 1,312 (+7.6%) | 856 (-29.9%) | 1,165 (-4.5%) |
| 60k | – | – | 605 | 1,071 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 1 | 302 | 299 (-0.9%) | 267 (-11.6%) | 229 (-24.1%) |
| 2 | 454 | 536 (+18.1%) | 266 (-41.3%) | 381 (-16.0%) |
| 4 | 618 | 848 (+37.3%) | 267 (-56.8%) | 637 (+3.2%) |

### Per stream (tok/s)

| Streams | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 1 | 310 | 312 (+0.8%) | 272 (-12.0%) | 233 (-24.8%) |
| 2 | 236 | 276 (+16.7%) | 273 (+15.5%) | 196 (-17.0%) |
| 4 | 161 | 219 (+35.7%) | 272 (+68.8%) | 163 (+1.1%) |

### TTFT p50 (s)

| Streams | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 1 | 0.045 | 0.074 (+63.3%) | 0.045 (-0.4%) | 0.041 (-10.1%) |
| 2 | 0.076 | 0.066 (-13.2%) | 1.01 (+1225.2%) | 0.076 (+0.2%) |
| 4 | 0.142 | 0.080 (-43.7%) | 2.93 (+1958.0%) | 0.078 (-45.2%) |

### TTFT p95 (s)

| Streams | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 1 | 0.046 | 0.075 (+63.7%) | 0.046 (-0.6%) | 0.041 (-11.2%) |
| 2 | 0.091 | 0.152 (+65.9%) | 1.97 (+2057.9%) | 0.077 (-15.6%) |
| 4 | 0.171 | 0.125 (-26.7%) | 5.80 (+3292.6%) | 0.079 (-54.0%) |

### TPOT (ms)

| Streams | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 1 | 3.23 | 3.20 (-0.8%) | 3.67 (+13.6%) | 4.30 (+33.0%) |
| 2 | 4.24 | 3.63 (-14.3%) | 3.67 (-13.4%) | 5.10 (+20.4%) |
| 4 | 6.20 | 4.57 (-26.3%) | 3.67 (-40.8%) | 6.13 (-1.1%) |

### Peak memory (GiB)

| Streams | llama.cpp Q5_0 (24 GiB) | TensorFold 1.4.7 MLX-4bit (24 GiB) | SGLang 1.0.1 NVFP4 (24 GiB) | vLLM 0.35.0 NVFP4 (24 GiB) |
|---|---|---|---|---|
| 1 | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 24.1 (+4.5%) |
| 2 | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 24.1 (+4.5%) |
| 4 | 23.1 | 20.2 (-12.5%) | 23.8 (+2.8%) | 24.1 (+4.5%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
