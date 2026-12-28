# Qwen4-35B-A3B UD3.5 UD-IQ3_S vs. UD-Q3_K_XL on 24 GiB (GB10)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | `qwen4-35b-a3b-ud35-iq3s-24gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (24 GiB discrete fit), model_revision=b068eecc |
| UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | `ud35-iq3s-eval` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (24 GiB discrete fit), model_revision=b068eecc |
| UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | `qwen4-35b-a3b-ud35-q3kxl-24gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (24 GiB discrete fit), model_revision=b068eecc |
| UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) | `ud35-q3kxl-eval` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (24 GiB discrete fit), model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 64.9 | 65.2 (+0.5%) | 59.3 (-8.6%) | 59.7 (-8.0%) |
| 2k | 63.8 | 63.6 (-0.3%) | 57.3 (-10.3%) | 57.7 (-9.5%) |
| 8k | 60.6 | 60.2 (-0.7%) | 54.4 (-10.2%) | 55.1 (-9.0%) |
| 16k | 60.1 | 61.2 (+1.8%) | 56.9 (-5.4%) | 55.3 (-8.0%) |
| 30k | 59.4 | – | 56.0 (-5.7%) | – |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 1,806 | 1,653 (-8.4%) | 1,803 (-0.2%) | 1,630 (-9.7%) |
| 2k | 2,239 | 2,185 (-2.4%) | 2,239 (+0.0%) | 2,205 (-1.5%) |
| 8k | 2,473 | 2,472 (-0.1%) | 2,484 (+0.4%) | 2,490 (+0.7%) |
| 16k | 2,437 | 2,430 (-0.3%) | 2,448 (+0.5%) | 2,463 (+1.1%) |
| 30k | 2,327 | – | 2,340 (+0.6%) | – |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 0.285 | 0.310 (+8.6%) | 0.287 (+0.6%) | 0.314 (+10.2%) |
| 2k | 0.912 | 0.935 (+2.5%) | 0.912 (-0.0%) | 0.926 (+1.6%) |
| 8k | 3.24 | 3.23 (-0.1%) | 3.23 (-0.1%) | 3.21 (-0.7%) |
| 16k | 6.57 | 6.58 (+0.3%) | 6.54 (-0.5%) | 6.51 (-0.8%) |
| 30k | 13.0 | – | 12.9 (-0.7%) | – |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 15.4 | 15.3 (-0.5%) | 16.9 (+9.4%) | 16.8 (+8.7%) |
| 2k | 15.7 | 15.7 (+0.3%) | 17.5 (+11.5%) | 17.3 (+10.5%) |
| 8k | 16.5 | 16.6 (+0.7%) | 18.4 (+11.4%) | 18.1 (+9.9%) |
| 16k | 16.6 | 16.3 (-1.8%) | 17.6 (+5.8%) | 18.1 (+8.7%) |
| 30k | 16.8 | – | 17.9 (+6.1%) | – |

### Total time (s, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 2.27 | 2.26 (-0.7%) | 2.42 (+6.4%) | 2.43 (+6.9%) |
| 2k | 2.91 | 2.94 (+0.9%) | 3.13 (+7.5%) | 3.15 (+8.1%) |
| 8k | 5.39 | 5.35 (-0.8%) | 5.59 (+3.7%) | 5.55 (+2.9%) |
| 16k | 8.69 | 8.67 (-0.3%) | 8.77 (+0.9%) | 8.84 (+1.7%) |
| 30k | 15.1 | – | 15.2 (+0.4%) | – |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 24.8 | 25.5 (+3.2%) | 25.5 (+2.9%) | 26.4 (+6.9%) |
| 2k | 24.8 | 25.5 (+2.9%) | 25.6 (+3.0%) | 26.4 (+6.6%) |
| 8k | 24.8 | 25.6 (+3.2%) | 25.7 (+3.3%) | 26.6 (+6.9%) |
| 16k | 24.8 | 25.8 (+4.1%) | 25.7 (+3.3%) | 26.8 (+7.8%) |
| 30k | 24.8 | – | 25.7 (+3.3%) | – |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 0.5k | 310 | 324 (+4.6%) | 282 (-8.9%) | 281 (-9.1%) |
| 2k | 311 | 314 (+1.1%) | 284 (-8.4%) | 282 (-9.1%) |
| 8k | 304 | 309 (+1.5%) | 247 (-18.6%) | 252 (-17.1%) |
| 16k | 308 | 300 (-2.4%) | 293 (-4.9%) | 280 (-9.0%) |
| 30k | 293 | – | 273 (-6.7%) | – |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 1 | 62.8 | 64.3 (+2.3%) | 57.8 (-8.0%) | 59.3 (-5.6%) |
| 2 | 107 | 108 (+1.0%) | 99.7 (-7.1%) | 96.3 (-10.3%) |
| 4 | 159 | 158 (-0.7%) | 148 (-6.9%) | 148 (-7.2%) |
| 8 | – | 218 | – | 205 |

### Per stream (tok/s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 1 | 63.7 | 65.1 (+2.2%) | 58.5 (-8.1%) | 60.0 (-5.7%) |
| 2 | 54.7 | 55.6 (+1.5%) | 50.8 (-7.3%) | 49.2 (-10.2%) |
| 4 | 41.0 | 40.8 (-0.4%) | 38.1 (-7.0%) | 38.0 (-7.3%) |
| 8 | – | 28.3 | – | 26.6 |

### TTFT p50 (s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 1 | 0.124 | 0.119 (-4.6%) | 0.127 (+2.0%) | 0.124 (-0.3%) |
| 2 | 0.202 | 0.207 (+2.0%) | 0.213 (+5.2%) | 0.211 (+4.4%) |
| 4 | 0.403 | 0.409 (+1.6%) | 0.425 (+5.6%) | 0.425 (+5.4%) |
| 8 | – | 0.740 | – | 0.752 |

### TTFT p95 (s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 1 | 0.127 | 0.125 (-1.8%) | 0.130 (+2.6%) | 0.128 (+0.7%) |
| 2 | 0.213 | 0.260 (+22.2%) | 0.270 (+26.9%) | 0.269 (+26.1%) |
| 4 | 0.423 | 0.439 (+4.0%) | 0.455 (+7.6%) | 0.464 (+9.8%) |
| 8 | – | 0.786 | – | 0.870 |

### TPOT (ms)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 1 | 15.7 | 15.4 (-2.2%) | 17.1 (+8.8%) | 16.7 (+6.0%) |
| 2 | 18.3 | 18.0 (-1.4%) | 19.7 (+7.9%) | 20.3 (+11.3%) |
| 4 | 24.4 | 24.5 (+0.4%) | 26.2 (+7.5%) | 26.3 (+7.8%) |
| 8 | – | 35.3 | – | 37.6 |

### Peak memory (GiB)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (4x32k, GB10) | UD3.5 UD-Q3_K_XL 24 GiB (8x16k, GB10) |
|---|---|---|---|---|
| 1 | 24.8 | 25.8 (+4.0%) | 25.6 (+3.4%) | 26.7 (+7.7%) |
| 2 | 24.7 | 25.7 (+4.0%) | 25.5 (+3.3%) | 26.6 (+7.7%) |
| 4 | 24.6 | 25.6 (+4.1%) | 25.4 (+3.4%) | 26.5 (+7.7%) |
| 8 | – | 25.4 | – | 26.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
