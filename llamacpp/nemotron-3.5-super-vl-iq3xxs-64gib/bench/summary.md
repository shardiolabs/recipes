# Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr | `nemotron-35-super-vl-iq3xxs-64gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA A100-SXM4-80GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 115 |
| 2k | 109 |
| 8k | 109 |
| 16k | 100.0 |
| 30k | 105 |
| 60k | 97.9 |
| 110k | 78.9 |

### Prompt processing (tok/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 820 |
| 2k | 1,127 |
| 8k | 1,264 |
| 16k | 1,294 |
| 30k | 1,301 |
| 60k | 1,289 |
| 110k | 1,255 |

### Time to first token (s, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 0.595 |
| 2k | 1.81 |
| 8k | 6.32 |
| 16k | 12.3 |
| 30k | 23.2 |
| 60k | 47.0 |
| 110k | 88.4 |

### Time per output token (ms, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 8.72 |
| 2k | 9.18 |
| 8k | 9.20 |
| 16k | 10.0 |
| 30k | 9.52 |
| 60k | 10.2 |
| 110k | 12.7 |

### Total time (s, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 1.70 |
| 2k | 2.97 |
| 8k | 7.48 |
| 16k | 13.6 |
| 30k | 24.4 |
| 60k | 48.2 |
| 110k | 89.8 |

### Peak memory (GiB, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 63.6 |
| 2k | 63.6 |
| 8k | 63.6 |
| 16k | 63.6 |
| 30k | 63.6 |
| 60k | 63.6 |
| 110k | 63.6 |

### Output bytes per second (B/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 0.5k | 514 |
| 2k | 529 |
| 8k | 525 |
| 16k | 486 |
| 30k | 455 |
| 60k | 467 |
| 110k | 378 |

## Concurrency

### Aggregate (tok/s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 108 |
| 2 | 120 |
| 4 | 130 |

### Per stream (tok/s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 115 |
| 2 | 65.0 |
| 4 | 37.4 |

### TTFT p50 (s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 0.298 |
| 2 | 0.511 |
| 4 | 1.05 |

### TTFT p95 (s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 0.301 |
| 2 | 0.606 |
| 4 | 1.15 |

### TPOT (ms)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 8.66 |
| 2 | 15.4 |
| 4 | 26.8 |

### Draft acceptance (%)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 54.7% |
| 2 | 53.9% |
| 4 | 48.9% |

### Tok/verify (τ) (tok/step)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 3.70 |
| 2 | 3.67 |
| 4 | 3.42 |

### Peak memory (GiB)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 64GiB All-GPU LiLiCorr |
|---|---|
| 1 | 63.6 |
| 2 | 63.6 |
| 4 | 63.6 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
