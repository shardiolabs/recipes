# Muse-Glimmer-1.5-30B — 3 Engines (BF16, RTX PRO 6000 Blackwell 96 GB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV).

| Series | Model | Measured | Meta |
|---|---|---|---|
| vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=vllm-0.35.0, gpu=RTX-PRO-6000-Blackwell-96GB, tier=96gib, quant=BF16 |
| SGLang fe4a794a (BF16+DF2, 96 GiB) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=sglang-fe4a794a, gpu=RTX-PRO-6000-Blackwell-96GB, tier=96gib, quant=BF16 |
| TensorFold PR#10942 (BF16 plain, C1-C8, 65k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=tensorfold-1.4.7+pr10942, gpu=RTX-PRO-6000-Blackwell-96GB, tier=96gib, quant=BF16 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 67.7 | 71.8 (+6.1%) | 24.8 (-63.3%) |
| 2k | 61.6 | 63.1 (+2.4%) | 23.8 (-61.4%) |
| 8k | 60.7 | 62.6 (+3.2%) | 23.1 (-61.8%) |
| 16k | 59.6 | 58.5 (-2.0%) | 22.4 (-62.5%) |
| 30k | 54.4 | 55.9 (+2.7%) | 21.1 (-61.3%) |
| 60k | 39.5 | 60.6 (+53.5%) | 18.0 (-54.4%) |

### Prompt processing (tok/s, higher is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 2,830 | 3,248 (+14.8%) | 1,975 (-30.2%) |
| 2k | 5,227 | 5,734 (+9.7%) | 3,750 (-28.3%) |
| 8k | 6,268 | 6,644 (+6.0%) | 4,628 (-26.2%) |
| 16k | 6,306 | 6,654 (+5.5%) | 4,388 (-30.4%) |
| 30k | 6,173 | 6,545 (+6.0%) | 3,988 (-35.4%) |
| 60k | 5,796 | 6,155 (+6.2%) | 3,292 (-43.2%) |

### Time to first token (s, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 0.175 | 0.153 (-12.2%) | 0.247 (+41.3%) |
| 2k | 0.391 | 0.359 (-8.1%) | 0.545 (+39.4%) |
| 8k | 1.28 | 1.20 (-6.2%) | 1.72 (+34.9%) |
| 16k | 2.54 | 2.42 (-4.7%) | 3.66 (+44.3%) |
| 30k | 4.89 | 4.61 (-5.8%) | 7.58 (+55.0%) |
| 60k | 10.5 | 9.86 (-5.7%) | 18.5 (+76.7%) |

### Time per output token (ms, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 14.8 | 13.9 (-5.7%) | 40.3 (+172.7%) |
| 2k | 16.2 | 15.9 (-2.4%) | 42.1 (+159.0%) |
| 8k | 16.5 | 16.0 (-3.1%) | 43.2 (+162.1%) |
| 16k | 16.8 | 17.1 (+2.0%) | 44.7 (+166.7%) |
| 30k | 18.4 | 17.9 (-2.6%) | 47.5 (+158.3%) |
| 60k | 25.3 | 16.5 (-34.9%) | 55.6 (+119.5%) |

### Total time (s, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 1.98 | 1.82 (-8.0%) | 5.32 (+169.2%) |
| 2k | 2.33 | 2.28 (-2.1%) | 5.85 (+151.2%) |
| 8k | 3.35 | 3.43 (+2.5%) | 7.17 (+113.9%) |
| 16k | 4.65 | 4.56 (-2.0%) | 9.30 (+99.8%) |
| 30k | 7.21 | 6.87 (-4.8%) | 13.6 (+87.9%) |
| 60k | 13.7 | 11.9 (-13.0%) | 25.5 (+86.6%) |

### Peak memory (GiB, lower is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 83.9 | 87.1 (+3.8%) | 60.4 (-28.0%) |
| 2k | 83.9 | 87.1 (+3.8%) | 60.4 (-28.0%) |
| 8k | 85.7 | 88.8 (+3.6%) | 60.4 (-29.6%) |
| 16k | 86.3 | 90.0 (+4.2%) | 60.4 (-30.1%) |
| 30k | 86.3 | 90.0 (+4.2%) | 60.4 (-30.1%) |
| 60k | 86.3 | 90.0 (+4.2%) | 60.9 (-29.4%) |

### Output bytes per second (B/s, higher is better)

| Context | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 0.5k | 389 | 386 (-0.8%) | 134 (-65.7%) |
| 2k | 324 | 339 (+4.6%) | 122 (-62.3%) |
| 8k | 302 | 335 (+11.1%) | 120 (-60.4%) |
| 16k | 287 | 298 (+3.9%) | 116 (-59.4%) |
| 30k | 268 | 301 (+12.2%) | 105 (-61.0%) |
| 60k | 201 | 309 (+53.7%) | 90.7 (-54.9%) |

## Concurrency

### Aggregate (tok/s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 1 | 80.7 | 69.1 (-14.4%) | 24.6 (-69.6%) |
| 2 | 128 | 132 (+3.3%) | 47.2 (-63.1%) |
| 4 | 215 | 204 (-5.4%) | 88.4 (-59.0%) |
| 8 | 322 | 358 (+11.1%) | 157 (-51.4%) |

### Per stream (tok/s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 1 | 80.9 | 69.7 (-13.9%) | 24.8 (-69.4%) |
| 2 | 70.2 | 70.3 (+0.2%) | 23.8 (-66.1%) |
| 4 | 74.4 | 68.3 (-8.2%) | 22.4 (-70.0%) |
| 8 | 65.6 | 65.3 (-0.3%) | 19.9 (-69.6%) |

### TTFT p50 (s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 1 | 0.144 | 0.133 (-7.6%) | 0.216 (+49.3%) |
| 2 | 0.172 | 0.139 (-19.5%) | 0.217 (+26.1%) |
| 4 | 0.218 | 0.137 (-36.8%) | 0.312 (+43.4%) |
| 8 | 0.332 | 0.141 (-57.6%) | 0.508 (+53.0%) |

### TTFT p95 (s)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 1 | 0.145 | 0.134 (-7.8%) | 0.217 (+49.7%) |
| 2 | 0.173 | 0.293 (+69.4%) | 0.313 (+80.9%) |
| 4 | 0.219 | 0.146 (-33.4%) | 0.316 (+44.3%) |
| 8 | 0.333 | 0.178 (-46.6%) | 0.512 (+53.7%) |

### TPOT (ms)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 1 | 12.4 | 14.4 (+16.2%) | 40.4 (+226.8%) |
| 2 | 14.3 | 14.3 (-0.5%) | 42.0 (+192.9%) |
| 4 | 13.5 | 14.6 (+8.7%) | 44.7 (+232.1%) |
| 8 | 15.3 | 15.3 (+0.3%) | 50.2 (+228.5%) |

### Peak memory (GiB)

| Streams | vLLM 0.35.0 (BF16+DF2, 96 GiB, BF16 KV) | SGLang fe4a794a (BF16+DF2, 96 GiB) | TensorFold PR#10942 (BF16 plain, C1-C8, 65k) |
|---|---|---|---|
| 1 | 86.3 | 90.0 (+4.2%) | 60.4 (-30.1%) |
| 2 | 86.3 | 90.0 (+4.2%) | 60.4 (-30.0%) |
| 4 | 86.3 | 90.0 (+4.2%) | 60.4 (-30.0%) |
| 8 | 86.3 | 90.0 (+4.2%) | 60.4 (-30.0%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
