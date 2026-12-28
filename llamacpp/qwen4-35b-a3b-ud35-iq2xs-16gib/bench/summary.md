# Qwen4-35B-A3B UD3.5 UD-IQ2_XS (16 GiB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-IQ2_XS 16 GiB (4x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-IQ2_XS 16 GiB (4x32k) | `qwen4-35b-a3b-ud35-iq2xs-16gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop 16 GB, model_revision=b068eecc |
| UD3.5 UD-IQ2_XS 16 GiB (8x16k) | `qwen4-35b-a3b-ud35-iq2xs-16gib-8x16k` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop 16 GB, model_revision=b068eecc |
| UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) | `qwen4-35b-a3b-ud35-iq2xs-16gib-mtp2` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop 16 GB, model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 107 | 103 (-3.6%) | 134 (+25.9%) |
| 2k | 105 | 98.5 (-6.0%) | 130 (+24.3%) |
| 8k | 98.1 | 93.9 (-4.2%) | 137 (+39.8%) |
| 16k | 100 | 97.8 (-2.3%) | 122 (+22.2%) |
| 30k | 98.2 | – | 129 (+31.5%) |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 2,125 | 2,320 (+9.2%) | 2,042 (-3.9%) |
| 2k | 3,456 | 3,455 (-0.0%) | 3,188 (-7.8%) |
| 8k | 4,295 | 3,748 (-12.8%) | 3,972 (-7.5%) |
| 16k | 4,317 | 4,315 (-0.1%) | 3,578 (-17.1%) |
| 30k | 4,099 | – | 3,869 (-5.6%) |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 0.243 | 0.213 (-12.4%) | 0.249 (+2.3%) |
| 2k | 0.588 | 0.598 (+1.8%) | 0.634 (+7.9%) |
| 8k | 1.87 | 2.15 (+15.3%) | 2.03 (+9.0%) |
| 16k | 3.70 | 3.71 (+0.1%) | 4.47 (+20.8%) |
| 30k | 7.37 | – | 7.81 (+5.9%) |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 9.39 | 9.74 (+3.7%) | 7.45 (-20.6%) |
| 2k | 9.54 | 10.2 (+6.4%) | 7.67 (-19.6%) |
| 8k | 10.2 | 10.6 (+4.4%) | 7.29 (-28.5%) |
| 16k | 9.98 | 10.2 (+2.4%) | 8.17 (-18.1%) |
| 30k | 10.2 | – | 7.74 (-23.9%) |

### Total time (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 1.43 | 1.50 (+4.5%) | 1.20 (-16.3%) |
| 2k | 1.80 | 1.87 (+3.7%) | 1.61 (-10.8%) |
| 8k | 3.16 | 3.50 (+10.9%) | 3.02 (-4.5%) |
| 16k | 4.98 | 5.01 (+0.6%) | 5.35 (+7.6%) |
| 30k | 8.67 | – | 8.79 (+1.5%) |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 14.1 | 14.2 (+1.1%) | 13.0 (-7.7%) |
| 2k | 14.1 | 14.2 (+1.1%) | 13.0 (-7.7%) |
| 8k | 14.1 | 14.2 (+1.1%) | 13.0 (-7.7%) |
| 16k | 14.1 | 14.2 (+1.1%) | 13.0 (-7.7%) |
| 30k | 14.1 | – | 13.0 (-7.7%) |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 0.5k | 511 | 499 (-2.3%) | 667 (+30.5%) |
| 2k | 534 | 479 (-10.3%) | 628 (+17.7%) |
| 8k | 470 | 459 (-2.4%) | 650 (+38.2%) |
| 16k | 499 | 495 (-0.9%) | 618 (+23.7%) |
| 30k | 502 | – | 657 (+30.8%) |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | 104 | 97.5 (-6.5%) | 117 (+12.3%) |
| 2 | 172 | 156 (-9.1%) | – |
| 4 | 252 | 233 (-7.6%) | – |
| 8 | – | 314 | – |

### Per stream (tok/s)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | 107 | 100 (-6.7%) | 122 (+13.4%) |
| 2 | 90.2 | 81.7 (-9.4%) | – |
| 4 | 66.8 | 61.9 (-7.3%) | – |
| 8 | – | 42.5 | – |

### TTFT p50 (s)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | 0.155 | 0.158 (+1.4%) | 0.178 (+14.8%) |
| 2 | 0.277 | 0.295 (+6.2%) | – |
| 4 | 0.547 | 0.562 (+2.8%) | – |
| 8 | – | 0.990 | – |

### TTFT p95 (s)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | 0.157 | 0.163 (+3.9%) | 0.272 (+73.0%) |
| 2 | 0.313 | 0.319 (+1.9%) | – |
| 4 | 0.567 | 0.601 (+6.1%) | – |
| 8 | – | 1.01 | – |

### TPOT (ms)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | 9.31 | 9.97 (+7.1%) | 8.21 (-11.8%) |
| 2 | 11.1 | 12.2 (+10.4%) | – |
| 4 | 15.0 | 16.1 (+7.9%) | – |
| 8 | – | 23.5 | – |

### Draft acceptance (%)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | – | – | 60.9% |
| 2 | – | – | – |
| 4 | – | – | – |
| 8 | – | – | – |

### Tok/verify (τ) (tok/step)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | – | – | 2.21 |
| 2 | – | – | – |
| 4 | – | – | – |
| 8 | – | – | – |

### Peak memory (GiB)

| Streams | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-IQ2_XS 16 GiB (8x16k) | UD3.5 UD-IQ2_XS 16 GiB (1x32k + MTP n=2) |
|---|---|---|---|
| 1 | 14.1 | 14.2 (+1.1%) | 13.0 (-7.7%) |
| 2 | 14.1 | 14.2 (+1.1%) | – |
| 4 | 14.1 | 14.2 (+1.1%) | – |
| 8 | – | 14.2 | – |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
