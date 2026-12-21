# LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) vs LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) vs LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) vs LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) vs LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) vs LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1).

| Series | Model | Measured | Meta |
|---|---|---|---|
| LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | `lfm25-24b-a2b-fp8-dspark-32gib` | 2026-12-21 | engine=sglang-1.0.1, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-FP8, model_revision=f54bf39547fd5b7955abb9fe8d1b151e31fbbddb |
| LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | `lfm25-24b-a2b-fp8-32gib` | 2026-12-21 | engine=sglang-1.0.1, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-FP8, model_revision=f54bf39547fd5b7955abb9fe8d1b151e31fbbddb |
| LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | `lfm25-24b-a2b-q8_0-32gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |
| LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | `lfm25-24b-a2b-q8_0-dspark-32gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-PRO-4500-Blackwell-32GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |
| LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | `lfm25-24b-a2b-qad-q4_0-plain-16gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-4090-Laptop-16GB, drafter=none, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |
| LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) | `lfm25-24b-a2b-qad-q4_0-dspark-16gib` | 2026-12-21 | engine=llamacpp-1.2.0-dev-b13560, gpu=RTX-4090-Laptop-16GB, drafter=dspark-k9, model_repo=LiquidAI/LFM2.5-24B-A2B-GGUF, model_revision=d790f111166905bfb36a81e12a403701ac23a1ca |

## Context sweep

### Generation (tok/s, higher is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 275 | 115 (-58.3%) | 165 (-40.1%) | 119 (-56.7%) | 183 (-33.7%) | 202 (-26.8%) |
| 1k | 187 | 113 (-39.4%) | 163 (-12.5%) | – | 178 (-4.6%) | 146 (-21.6%) |
| 2k | 170 | 116 (-32.2%) | 163 (-4.3%) | 102 (-40.2%) | 180 (+5.5%) | 140 (-17.7%) |
| 4k | 160 | 114 (-28.9%) | 165 (+2.9%) | – | 179 (+11.3%) | 154 (-3.9%) |
| 8k | 154 | 111 (-28.1%) | 160 (+3.5%) | 109 (-29.2%) | 172 (+11.7%) | 143 (-7.2%) |
| 16k | 116 | 109 (-6.5%) | 151 (+29.8%) | 91.6 (-21.0%) | 164 (+41.1%) | 120 (+3.6%) |
| 24k | – | – | – | – | 155 | 77.4 |
| 32k | 75.0 | 104 (+38.9%) | 139 (+85.1%) | 58.1 (-22.5%) | – | – |
| 48k | 56.3 | 108 (+92.2%) | – | – | – | – |

### Prompt processing (tok/s, higher is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 4,062 | 3,710 (-8.7%) | 5,898 (+45.2%) | 2,801 (-31.0%) | 6,837 (+68.3%) | 6,268 (+54.3%) |
| 1k | 9,344 | 6,361 (-31.9%) | 5,466 (-41.5%) | – | 7,404 (-20.8%) | 6,528 (-30.1%) |
| 2k | 17,903 | 13,437 (-24.9%) | 5,026 (-71.9%) | 3,532 (-80.3%) | 8,051 (-55.0%) | 7,135 (-60.1%) |
| 4k | 25,674 | 23,163 (-9.8%) | 6,124 (-76.1%) | – | 8,356 (-67.5%) | 7,755 (-69.8%) |
| 8k | 25,148 | 24,537 (-2.4%) | 5,684 (-77.4%) | 4,785 (-81.0%) | 8,365 (-66.7%) | 7,780 (-69.1%) |
| 16k | 24,477 | 25,360 (+3.6%) | 5,631 (-77.0%) | 4,548 (-81.4%) | 8,045 (-67.1%) | 7,334 (-70.0%) |
| 24k | – | – | – | – | 7,809 | 7,042 |
| 32k | 19,511 | 22,298 (+14.3%) | 5,203 (-73.3%) | 4,331 (-77.8%) | – | – |
| 48k | 17,899 | 20,253 (+13.2%) | – | – | – | – |

### Time to first token (s, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 0.128 | 0.134 (+5.1%) | 0.085 (-33.1%) | 0.183 (+43.6%) | 0.075 (-41.2%) | 0.079 (-38.2%) |
| 1k | 0.106 | 0.155 (+46.9%) | 0.181 (+70.9%) | – | 0.133 (+26.2%) | 0.151 (+43.1%) |
| 2k | 0.113 | 0.154 (+36.9%) | 0.402 (+256.2%) | 0.578 (+412.6%) | 0.253 (+124.1%) | 0.283 (+150.9%) |
| 4k | 0.158 | 0.176 (+10.8%) | 0.660 (+316.6%) | – | 0.481 (+203.6%) | 0.524 (+231.1%) |
| 8k | 0.322 | 0.332 (+3.2%) | 1.43 (+345.2%) | 1.69 (+425.2%) | 0.954 (+196.5%) | 1.03 (+219.1%) |
| 16k | 0.661 | 0.638 (-3.5%) | 2.84 (+329.0%) | 3.52 (+432.6%) | 1.98 (+200.3%) | 2.18 (+229.4%) |
| 24k | – | – | – | – | 3.09 | 3.42 |
| 32k | 1.65 | 1.45 (-12.4%) | 6.20 (+275.1%) | 7.45 (+350.6%) | – | – |
| 48k | 2.70 | 2.38 (-11.6%) | – | – | – | – |

### Time per output token (ms, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 3.63 | 8.72 (+140.1%) | 6.06 (+67.0%) | 8.39 (+130.9%) | 5.48 (+50.8%) | 4.96 (+36.6%) |
| 1k | 5.36 | 8.85 (+65.1%) | 6.13 (+14.3%) | – | 5.62 (+4.8%) | 6.84 (+27.6%) |
| 2k | 5.87 | 8.65 (+47.5%) | 6.13 (+4.5%) | 9.80 (+67.1%) | 5.56 (-5.3%) | 7.13 (+21.5%) |
| 4k | 6.24 | 8.77 (+40.6%) | 6.06 (-2.8%) | – | 5.60 (-10.2%) | 6.49 (+4.0%) |
| 8k | 6.49 | 9.02 (+39.0%) | 6.27 (-3.4%) | 9.16 (+41.2%) | 5.81 (-10.5%) | 6.99 (+7.8%) |
| 16k | 8.62 | 9.22 (+6.9%) | 6.64 (-22.9%) | 10.9 (+26.6%) | 6.11 (-29.1%) | 8.32 (-3.5%) |
| 24k | – | – | – | – | 6.47 | 12.9 |
| 32k | 13.3 | 9.60 (-28.0%) | 7.20 (-46.0%) | 17.2 (+29.0%) | – | – |
| 48k | 17.8 | 9.24 (-48.0%) | – | – | – | – |

### Total time (s, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 1.03 | 2.36 (+130.1%) | 1.63 (+59.3%) | 2.30 (+124.4%) | 1.47 (+43.5%) | 1.34 (+30.9%) |
| 1k | 1.48 | 2.41 (+63.6%) | 1.75 (+18.3%) | – | 1.57 (+6.2%) | 1.90 (+28.5%) |
| 2k | 1.60 | 2.34 (+45.9%) | 1.97 (+22.6%) | 3.03 (+89.2%) | 1.67 (+3.9%) | 2.08 (+29.9%) |
| 4k | 1.75 | 2.40 (+37.2%) | 2.21 (+26.1%) | – | 1.91 (+9.1%) | 2.18 (+24.6%) |
| 8k | 1.97 | 2.63 (+33.7%) | 3.01 (+52.7%) | 4.05 (+105.6%) | 2.43 (+23.6%) | 2.84 (+44.0%) |
| 16k | 2.85 | 2.99 (+4.9%) | 4.52 (+58.4%) | 6.34 (+122.3%) | 3.54 (+24.2%) | 4.32 (+51.6%) |
| 24k | – | – | – | – | 4.73 | 6.71 |
| 32k | 4.88 | 3.90 (-20.2%) | 8.04 (+64.7%) | 11.8 (+142.6%) | – | – |
| 48k | 7.21 | 4.74 (-34.2%) | – | – | – | – |

### Peak memory (GiB, lower is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | 13.9 (-52.9%) | 15.6 (-47.3%) |
| 1k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | – | 13.9 (-52.9%) | 15.6 (-47.4%) |
| 2k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | 13.9 (-52.9%) | 15.6 (-47.4%) |
| 4k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | – | 13.9 (-52.9%) | 15.6 (-47.4%) |
| 8k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | 13.9 (-52.9%) | 15.6 (-47.4%) |
| 16k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | 13.9 (-52.9%) | 15.6 (-47.4%) |
| 24k | – | – | – | – | 13.9 | 15.6 |
| 32k | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | – | – |
| 48k | 29.6 | 29.1 (-1.7%) | – | – | – | – |

### Output bytes per second (B/s, higher is better)

| Context | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 0.5k | 1,498 | 560 (-62.6%) | 783 (-47.7%) | 575 (-61.6%) | 949 (-36.7%) | 1,080 (-27.9%) |
| 1k | 948 | 601 (-36.7%) | 862 (-9.2%) | – | 897 (-5.4%) | 750 (-20.9%) |
| 2k | 846 | 538 (-36.4%) | 793 (-6.3%) | 498 (-41.2%) | 799 (-5.6%) | 656 (-22.5%) |
| 4k | 710 | 516 (-27.3%) | 791 (+11.4%) | – | 804 (+13.3%) | 720 (+1.4%) |
| 8k | 698 | 497 (-28.9%) | 730 (+4.6%) | 475 (-32.0%) | 792 (+13.4%) | 626 (-10.3%) |
| 16k | 568 | 486 (-14.5%) | 636 (+12.0%) | 396 (-30.2%) | 694 (+22.1%) | 536 (-5.6%) |
| 24k | – | – | – | – | 758 | 383 |
| 32k | 322 | 453 (+40.7%) | 628 (+94.7%) | 288 (-10.7%) | – | – |
| 48k | 264 | 531 (+101.3%) | – | – | – | – |

## Concurrency

### Aggregate (tok/s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | 133 | 131 (-1.7%) | 167 (+25.2%) | 120 (-9.5%) | 182 (+37.1%) | 137 (+2.9%) |
| 2 | 205 | 184 (-10.1%) | 213 (+4.1%) | 138 (-32.7%) | 237 (+15.7%) | 163 (-20.3%) |
| 4 | 366 | 285 (-22.1%) | 268 (-26.7%) | 191 (-47.7%) | – | – |
| 8 | 583 | 436 (-25.2%) | – | – | – | – |

### Per stream (tok/s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | 138 | 134 (-3.2%) | 169 (+22.3%) | 122 (-11.8%) | 185 (+33.7%) | 138 (+0.1%) |
| 2 | 116 | 95.0 (-18.3%) | 109 (-6.6%) | 73.2 (-37.1%) | 120 (+3.1%) | 87.4 (-24.9%) |
| 4 | 99.8 | 73.9 (-26.0%) | 68.1 (-31.7%) | 51.8 (-48.1%) | – | – |
| 8 | 84.7 | 55.4 (-34.6%) | – | – | – | – |

### TTFT p50 (s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | 0.175 | 0.099 (-43.7%) | 0.053 (-69.8%) | 0.061 (-65.4%) | 0.044 (-75.1%) | 0.048 (-72.8%) |
| 2 | 0.179 | 0.162 (-9.3%) | 0.101 (-43.6%) | 0.138 (-22.7%) | 0.065 (-63.8%) | 0.109 (-38.9%) |
| 4 | 0.211 | 0.217 (+2.7%) | 0.148 (-30.0%) | 0.208 (-1.3%) | – | – |
| 8 | 0.204 | 0.201 (-1.2%) | – | – | – | – |

### TTFT p95 (s)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | 0.246 | 0.101 (-59.1%) | 0.063 (-74.5%) | 0.063 (-74.4%) | 0.044 (-82.1%) | 0.048 (-80.5%) |
| 2 | 0.305 | 0.247 (-19.0%) | 0.106 (-65.3%) | 0.144 (-52.7%) | 0.074 (-75.9%) | 0.120 (-60.7%) |
| 4 | 0.241 | 0.483 (+100.7%) | 0.174 (-27.6%) | 0.279 (+15.8%) | – | – |
| 8 | 0.228 | 0.240 (+5.4%) | – | – | – | – |

### TPOT (ms)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | 7.34 | 7.46 (+1.8%) | 5.91 (-19.4%) | 8.24 (+12.4%) | 5.41 (-26.3%) | 7.24 (-1.3%) |
| 2 | 8.61 | 10.5 (+22.2%) | 9.20 (+6.8%) | 13.7 (+58.6%) | 8.34 (-3.2%) | 11.4 (+32.9%) |
| 4 | 10.0 | 13.5 (+35.1%) | 14.7 (+46.5%) | 19.3 (+92.9%) | – | – |
| 8 | 11.8 | 18.0 (+52.9%) | – | – | – | – |

### Draft acceptance (%)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | – | – | – | 21.3% | – | 23.3% |
| 2 | – | – | – | 19.9% | – | 20.8% |
| 4 | – | – | – | 22.5% | – | – |
| 8 | – | – | – | – | – | – |

### Peak memory (GiB)

| Streams | LFM2.5-24B-A2B FP8 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B FP8 plain (32 GiB RTX PRO 4500 Blackwell, SGLang 1.0.1) | LFM2.5-24B-A2B Q8_0 plain (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B Q8_0 + DSpark-9 (32 GiB RTX PRO 4500 Blackwell, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 plain (16 GiB RTX 4090 Laptop, llama.cpp b13560) | LFM2.5-24B-A2B QAD-Q4_0 + DSpark-9 (16 GiB RTX 4090 Laptop, llama.cpp b13560) |
|---|---|---|---|---|---|---|
| 1 | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | 13.9 (-52.9%) | 15.6 (-47.4%) |
| 2 | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | 13.9 (-52.9%) | 15.6 (-47.3%) |
| 4 | 29.6 | 29.1 (-1.7%) | 25.8 (-12.7%) | 27.9 (-5.6%) | – | – |
| 8 | 29.6 | 29.1 (-1.7%) | – | – | – | – |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
