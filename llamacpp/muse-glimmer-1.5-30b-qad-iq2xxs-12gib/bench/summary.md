# Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) | `muse-glimmer-15-30b-qad-iq2xxs-12gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+237d044, gpu=RTX PRO 6000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 1,208 |
| 1k | 1,193 |
| 2k | 1,185 |
| 4k | 858 |
| 8k | 839 |
| 16k | 847 |
| 30k | 741 |

### Prompt processing (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 3,491 |
| 1k | 3,777 |
| 2k | 3,863 |
| 4k | 4,135 |
| 8k | 4,334 |
| 16k | 4,367 |
| 30k | 4,281 |

### Time to first token (s, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 0.142 |
| 1k | 0.263 |
| 2k | 0.534 |
| 4k | 0.969 |
| 8k | 1.86 |
| 16k | 3.67 |
| 30k | 7.06 |

### Time per output token (ms, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 0.828 |
| 1k | 0.838 |
| 2k | 0.844 |
| 4k | 1.17 |
| 8k | 1.19 |
| 16k | 1.18 |
| 30k | 1.35 |

### Total time (s, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 0.248 |
| 1k | 0.370 |
| 2k | 0.640 |
| 4k | 1.12 |
| 8k | 2.01 |
| 16k | 3.82 |
| 30k | 7.25 |

### Peak memory (GiB, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 11.1 |
| 1k | 11.1 |
| 2k | 11.1 |
| 4k | 11.1 |
| 8k | 11.1 |
| 16k | 11.1 |
| 30k | 11.1 |

### Output bytes per second (B/s, higher is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 0.5k | 6,556 |
| 1k | 6,689 |
| 2k | 6,785 |
| 4k | 4,813 |
| 8k | 4,529 |
| 16k | 4,655 |
| 30k | 4,032 |

## Concurrency

### Aggregate (tok/s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 175 |
| 2 | 213 |

### Per stream (tok/s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 179 |
| 2 | 117 |

### TTFT p50 (s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 0.081 |
| 2 | 0.138 |

### TTFT p95 (s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 0.083 |
| 2 | 0.176 |

### TPOT (ms)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 5.58 |
| 2 | 8.57 |

### Draft acceptance (%)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 16.3% |
| 2 | 13.4% |

### Tok/verify (τ) (tok/step)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 3.46 |
| 2 | 3.04 |

### Peak memory (GiB)

| Streams | Muse-Glimmer-1.5-30B QAD IQ2_XXS (12 GiB) |
|---|---|
| 1 | 11.1 |
| 2 | 11.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
