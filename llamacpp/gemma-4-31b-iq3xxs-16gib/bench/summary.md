# Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP | `gemma4-31b-iq3xxs-16gib-mtp` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 5060 Ti |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 43.0 |
| 2k | 40.5 |
| 8k | 34.8 |
| 16k | 35.1 |
| 30k | 28.7 |

### Prompt processing (tok/s, higher is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 574 |
| 2k | 573 |
| 8k | 759 |
| 16k | 751 |
| 30k | 671 |

### Time to first token (s, lower is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 0.841 |
| 2k | 3.56 |
| 8k | 10.5 |
| 16k | 21.3 |
| 30k | 45.0 |

### Time per output token (ms, lower is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 23.3 |
| 2k | 24.7 |
| 8k | 28.7 |
| 16k | 28.5 |
| 30k | 34.9 |

### Total time (s, lower is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 3.79 |
| 2k | 6.70 |
| 8k | 14.1 |
| 16k | 25.0 |
| 30k | 49.4 |

### Peak memory (GiB, lower is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 14.0 |
| 2k | 14.0 |
| 8k | 14.0 |
| 16k | 14.0 |
| 30k | 14.0 |

### Output bytes per second (B/s, higher is better)

| Context | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 0.5k | 228 |
| 2k | 215 |
| 8k | 186 |
| 16k | 185 |
| 30k | 153 |

## Concurrency

### Aggregate (tok/s)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 45.6 |

### Per stream (tok/s)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 46.2 |

### TTFT p50 (s)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 0.169 |

### TTFT p95 (s)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 0.170 |

### TPOT (ms)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 21.7 |

### Draft acceptance (%)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 67.6% |

### Tok/verify (τ) (tok/step)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 2.34 |

### Peak memory (GiB)

| Streams | Gemma-4-31B UD-IQ3_XXS 16GiB All-GPU MTP |
|---|---|
| 1 | 14.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
