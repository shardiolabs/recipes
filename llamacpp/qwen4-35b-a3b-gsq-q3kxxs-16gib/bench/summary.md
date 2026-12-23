# Qwen4-35B-A3B GSQ-RCO on 16 GiB (llama.cpp 1.2.0-dev)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with GSQ-RCO Q3_K_XXS (4x16k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| GSQ-RCO Q3_K_XXS (4x16k) | `qwen4-35b-a3b-gsq-q3kxxs-16gib` | 2026-12-23 | keystone=0.5.7, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop 16 GB, model_revision=38e9fe26 |
| GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | `qwen4-35b-a3b-gsq-q3kxxs-16gib-mtp2` | 2026-12-23 | keystone=0.5.7, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop 16 GB, model_revision=38e9fe26 |
| GSQ-RCO IQ3_XXS (1x32k) | `qwen4-35b-a3b-gsq-iq3xxs-16gib` | 2026-12-23 | keystone=0.5.7, engine=llamacpp-1.2.0-dev+5c9cd37, gpu=RTX 4090 Laptop 16 GB, model_revision=38e9fe26 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 103 | 136 (+31.6%) | 106 (+2.7%) |
| 2k | 104 | 131 (+26.5%) | 101 (-2.4%) |
| 8k | 99.5 | 144 (+45.0%) | 101 (+1.1%) |
| 16k | 101 | 133 (+32.5%) | 102 (+1.7%) |
| 30k | – | 130 | 103 |

### Prompt processing (tok/s, higher is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 2,397 | 2,113 (-11.9%) | 2,143 (-10.6%) |
| 2k | 3,794 | 3,385 (-10.8%) | 3,046 (-19.7%) |
| 8k | 4,838 | 4,260 (-11.9%) | 4,128 (-14.7%) |
| 16k | 4,831 | 4,394 (-9.1%) | 4,380 (-9.3%) |
| 30k | – | 4,368 | 4,382 |

### Time to first token (s, lower is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 0.216 | 0.242 (+12.4%) | 0.241 (+11.6%) |
| 2k | 0.538 | 0.597 (+10.9%) | 0.666 (+23.8%) |
| 8k | 1.66 | 1.88 (+13.1%) | 1.94 (+16.7%) |
| 16k | 3.31 | 3.66 (+10.4%) | 3.65 (+10.3%) |
| 30k | – | 6.90 | 6.89 |

### Time per output token (ms, lower is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 9.68 | 7.35 (-24.0%) | 9.42 (-2.7%) |
| 2k | 9.65 | 7.63 (-20.9%) | 9.89 (+2.5%) |
| 8k | 10.0 | 6.93 (-31.1%) | 9.94 (-1.1%) |
| 16k | 9.94 | 7.50 (-24.5%) | 9.77 (-1.7%) |
| 30k | – | 7.71 | 9.73 |

### Total time (s, lower is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 1.45 | 1.17 (-19.0%) | 1.44 (-0.8%) |
| 2k | 1.78 | 1.59 (-10.4%) | 1.93 (+8.3%) |
| 8k | 2.94 | 2.76 (-6.1%) | 3.20 (+8.9%) |
| 16k | 4.58 | 4.60 (+0.4%) | 4.93 (+7.6%) |
| 30k | – | 7.91 | 8.12 |

### Peak memory (GiB, lower is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 13.7 | 13.7 (-0.5%) | 14.1 (+2.4%) |
| 2k | 13.7 | 13.7 (-0.5%) | 14.1 (+2.4%) |
| 8k | 13.7 | 13.7 (-0.5%) | 14.1 (+2.4%) |
| 16k | 13.7 | 13.7 (-0.5%) | 14.1 (+2.4%) |
| 30k | – | 13.7 | 14.1 |

### Output bytes per second (B/s, higher is better)

| Context | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 0.5k | 507 | 657 (+29.7%) | 525 (+3.6%) |
| 2k | 484 | 664 (+37.0%) | 506 (+4.4%) |
| 8k | 491 | 715 (+45.5%) | 520 (+5.9%) |
| 16k | 496 | 694 (+40.0%) | 513 (+3.5%) |
| 30k | – | 645 | 518 |

## Concurrency

### Aggregate (tok/s)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | 103 | 141 (+36.7%) | 103 (-0.7%) |
| 2 | 165 | – | – |
| 4 | 248 | – | – |

### Per stream (tok/s)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | 106 | 147 (+38.9%) | 105 (-0.5%) |
| 2 | 86.1 | – | – |
| 4 | 65.6 | – | – |

### TTFT p50 (s)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | 0.138 | 0.158 (+14.8%) | 0.147 (+7.1%) |
| 2 | 0.247 | – | – |
| 4 | 0.503 | – | – |

### TTFT p95 (s)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | 0.143 | 0.160 (+11.4%) | 0.155 (+7.9%) |
| 2 | 0.282 | – | – |
| 4 | 0.517 | – | – |

### TPOT (ms)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | 9.44 | 6.80 (-28.0%) | 9.49 (+0.5%) |
| 2 | 11.6 | – | – |
| 4 | 15.2 | – | – |

### Draft acceptance (%)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | – | 65.4% | – |
| 2 | – | – | – |
| 4 | – | – | – |

### Mean accept len (tok/step)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | – | 2.30 | – |
| 2 | – | – | – |
| 4 | – | – | – |

### Peak memory (GiB)

| Streams | GSQ-RCO Q3_K_XXS (4x16k) | GSQ-RCO Q3_K_XXS (1x32k + MTP n=2) | GSQ-RCO IQ3_XXS (1x32k) |
|---|---|---|---|
| 1 | 13.7 | 13.7 (-0.5%) | 14.1 (+2.4%) |
| 2 | 13.7 | – | – |
| 4 | 13.7 | – | – |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
