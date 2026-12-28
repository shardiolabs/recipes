# Qwen4-35B-A3B UD3.5 UD-IQ3_S (24 GiB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | `qwen4-35b-a3b-ud35-iq3s-24gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (24 GiB discrete fit), model_revision=b068eecc |
| UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) | `ud35-iq3s-eval` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=NVIDIA GB10 128 GB (24 GiB discrete fit), model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 64.9 | 65.2 (+0.5%) |
| 2k | 63.8 | 63.6 (-0.3%) |
| 8k | 60.6 | 60.2 (-0.7%) |
| 16k | 60.1 | 61.2 (+1.8%) |
| 30k | 59.4 | – |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 1,806 | 1,653 (-8.4%) |
| 2k | 2,239 | 2,185 (-2.4%) |
| 8k | 2,473 | 2,472 (-0.1%) |
| 16k | 2,437 | 2,430 (-0.3%) |
| 30k | 2,327 | – |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 0.285 | 0.310 (+8.6%) |
| 2k | 0.912 | 0.935 (+2.5%) |
| 8k | 3.24 | 3.23 (-0.1%) |
| 16k | 6.57 | 6.58 (+0.3%) |
| 30k | 13.0 | – |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 15.4 | 15.3 (-0.5%) |
| 2k | 15.7 | 15.7 (+0.3%) |
| 8k | 16.5 | 16.6 (+0.7%) |
| 16k | 16.6 | 16.3 (-1.8%) |
| 30k | 16.8 | – |

### Total time (s, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 2.27 | 2.26 (-0.7%) |
| 2k | 2.91 | 2.94 (+0.9%) |
| 8k | 5.39 | 5.35 (-0.8%) |
| 16k | 8.69 | 8.67 (-0.3%) |
| 30k | 15.1 | – |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 24.8 | 25.5 (+3.2%) |
| 2k | 24.8 | 25.5 (+2.9%) |
| 8k | 24.8 | 25.6 (+3.2%) |
| 16k | 24.8 | 25.8 (+4.1%) |
| 30k | 24.8 | – |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 0.5k | 310 | 324 (+4.6%) |
| 2k | 311 | 314 (+1.1%) |
| 8k | 304 | 309 (+1.5%) |
| 16k | 308 | 300 (-2.4%) |
| 30k | 293 | – |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 1 | 62.8 | 64.3 (+2.3%) |
| 2 | 107 | 108 (+1.0%) |
| 4 | 159 | 158 (-0.7%) |
| 8 | – | 218 |

### Per stream (tok/s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 1 | 63.7 | 65.1 (+2.2%) |
| 2 | 54.7 | 55.6 (+1.5%) |
| 4 | 41.0 | 40.8 (-0.4%) |
| 8 | – | 28.3 |

### TTFT p50 (s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 1 | 0.124 | 0.119 (-4.6%) |
| 2 | 0.202 | 0.207 (+2.0%) |
| 4 | 0.403 | 0.409 (+1.6%) |
| 8 | – | 0.740 |

### TTFT p95 (s)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 1 | 0.127 | 0.125 (-1.8%) |
| 2 | 0.213 | 0.260 (+22.2%) |
| 4 | 0.423 | 0.439 (+4.0%) |
| 8 | – | 0.786 |

### TPOT (ms)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 1 | 15.7 | 15.4 (-2.2%) |
| 2 | 18.3 | 18.0 (-1.4%) |
| 4 | 24.4 | 24.5 (+0.4%) |
| 8 | – | 35.3 |

### Peak memory (GiB)

| Streams | UD3.5 UD-IQ3_S 24 GiB (4x32k, GB10) | UD3.5 UD-IQ3_S 24 GiB (8x16k, GB10) |
|---|---|---|
| 1 | 24.8 | 25.8 (+4.0%) |
| 2 | 24.7 | 25.7 (+4.0%) |
| 4 | 24.6 | 25.6 (+4.1%) |
| 8 | – | 25.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
