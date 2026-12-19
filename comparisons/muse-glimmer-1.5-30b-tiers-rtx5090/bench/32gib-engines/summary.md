# Muse-Glimmer-1.5-30B - 32 GiB tier (llama.cpp vs SGLang vs vLLM)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | `muse-glimmer-15-30b-llamacpp-32gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | `muse-glimmer-15-30b-sglang-32gib` | 2026-12-19 | keystone=0.5.0-direct, engine=sglang-pr59492, gpu=RTX-5090-32GB |
| vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) | `muse-glimmer-15-30b-vllm-32gib` | 2026-12-19 | keystone=0.5.0, engine=vllm-pr75696, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 184 | 175 (-4.8%) | 222 (+21.0%) |
| 2k | 173 | 177 (+2.4%) | 204 (+18.2%) |
| 8k | 152 | 148 (-2.7%) | 174 (+15.1%) |
| 16k | 155 | 134 (-13.8%) | 158 (+1.6%) |
| 30k | 153 | 148 (-3.5%) | 151 (-1.1%) |
| 60k | – | 127 | 157 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 2,498 | 3,955 (+58.3%) | 5,062 (+102.6%) |
| 2k | 3,281 | 4,141 (+26.2%) | 8,635 (+163.1%) |
| 8k | 3,952 | 4,051 (+2.5%) | 9,550 (+141.6%) |
| 16k | 4,181 | 3,974 (-5.0%) | 9,297 (+122.4%) |
| 30k | 4,066 | 3,854 (-5.2%) | 8,664 (+113.1%) |
| 60k | – | 3,618 | 7,399 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 0.200 | 0.126 (-37.0%) | 0.097 (-51.2%) |
| 2k | 0.612 | 0.493 (-19.4%) | 0.234 (-61.8%) |
| 8k | 2.05 | 1.97 (-4.3%) | 0.836 (-59.3%) |
| 16k | 3.86 | 4.03 (+4.3%) | 1.72 (-55.4%) |
| 30k | 7.43 | 7.85 (+5.6%) | 3.48 (-53.2%) |
| 60k | – | 16.7 | 8.20 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 5.45 | 5.73 (+5.1%) | 4.51 (-17.3%) |
| 2k | 5.79 | 5.65 (-2.3%) | 4.90 (-15.4%) |
| 8k | 6.59 | 6.78 (+2.8%) | 5.73 (-13.1%) |
| 16k | 6.45 | 7.48 (+16.0%) | 6.35 (-1.6%) |
| 30k | 6.54 | 6.77 (+3.6%) | 6.61 (+1.1%) |
| 60k | – | 7.86 | 6.36 |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 0.892 | 0.854 (-4.3%) | 0.669 (-25.0%) |
| 2k | 1.33 | 1.22 (-8.4%) | 0.857 (-35.6%) |
| 8k | 2.90 | 2.83 (-2.4%) | 1.57 (-45.7%) |
| 16k | 4.65 | 4.98 (+7.2%) | 2.53 (-45.6%) |
| 30k | 8.24 | 8.71 (+5.7%) | 4.32 (-47.5%) |
| 60k | – | 17.7 | 8.97 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 2k | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 8k | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 16k | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 30k | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 60k | – | 30.5 | 28.3 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 0.5k | 893 | 890 (-0.4%) | 1,147 (+28.4%) |
| 2k | 852 | 887 (+4.1%) | 952 (+11.7%) |
| 8k | 761 | 719 (-5.4%) | 846 (+11.3%) |
| 16k | 740 | 722 (-2.4%) | 809 (+9.3%) |
| 30k | 774 | 746 (-3.6%) | 797 (+2.9%) |
| 60k | – | 679 | 814 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 166 | 187 (+12.7%) | 200 (+20.6%) |
| 2 | 272 | 301 (+10.9%) | 371 (+36.5%) |
| 4 | 193 | 399 (+106.6%) | 537 (+177.9%) |
| 8 | 301 | 467 (+55.0%) | 790 (+162.2%) |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 175 | 190 (+8.8%) | 205 (+17.3%) |
| 2 | 148 | 163 (+10.0%) | 207 (+39.8%) |
| 4 | 53.6 | 113 (+111.5%) | 164 (+205.4%) |
| 8 | 46.4 | 68.9 (+48.4%) | 122 (+162.1%) |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 0.150 | 0.056 (-62.7%) | 0.072 (-52.0%) |
| 2 | 0.179 | 0.053 (-70.6%) | 0.100 (-44.1%) |
| 4 | 0.267 | 0.074 (-72.3%) | 0.152 (-43.1%) |
| 8 | 0.298 | 0.108 (-63.9%) | 0.238 (-20.3%) |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 0.166 | 0.056 (-66.2%) | 0.072 (-56.5%) |
| 2 | 0.272 | 0.082 (-70.0%) | 0.108 (-60.1%) |
| 4 | 0.285 | 0.076 (-73.5%) | 0.156 (-45.5%) |
| 8 | 0.448 | 0.109 (-75.6%) | 0.239 (-46.7%) |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 5.71 | 5.25 (-8.1%) | 4.87 (-14.8%) |
| 2 | 6.75 | 6.15 (-8.9%) | 4.82 (-28.6%) |
| 4 | 18.6 | 8.82 (-52.7%) | 6.10 (-67.3%) |
| 8 | 21.5 | 14.5 (-32.6%) | 8.21 (-61.9%) |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 14.6% | – | – |
| 2 | 15.9% | – | – |
| 4 | 14.9% | – | – |
| 8 | 14.8% | – | – |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | vLLM NVFP4 + DFlash-2 (32 GiB, nvfp4_swa_fp8 KV, C8) |
|---|---|---|---|
| 1 | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 2 | 24.4 | 30.5 (+25.0%) | 28.3 (+16.2%) |
| 4 | 24.4 | 30.5 (+25.0%) | 28.3 (+16.1%) |
| 8 | 24.4 | 30.5 (+25.0%) | 28.3 (+16.1%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
