# Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) | `muse-glimmer-15-30b-qad-iq3xxs-16gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+237d044, gpu=RTX PRO 6000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 1,122 |
| 1k | 1,118 |
| 2k | 1,108 |
| 4k | 773 |
| 8k | 772 |
| 16k | 693 |
| 30k | 606 |

### Prompt processing (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 3,260 |
| 1k | 3,548 |
| 2k | 3,496 |
| 4k | 3,941 |
| 8k | 4,106 |
| 16k | 4,172 |
| 30k | 4,069 |

### Time to first token (s, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 0.152 |
| 1k | 0.279 |
| 2k | 0.575 |
| 4k | 1.02 |
| 8k | 1.94 |
| 16k | 3.84 |
| 30k | 7.43 |

### Time per output token (ms, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 0.891 |
| 1k | 0.894 |
| 2k | 0.903 |
| 4k | 1.29 |
| 8k | 1.29 |
| 16k | 1.44 |
| 30k | 1.65 |

### Total time (s, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 0.265 |
| 1k | 0.395 |
| 2k | 0.689 |
| 4k | 1.18 |
| 8k | 2.11 |
| 16k | 4.03 |
| 30k | 7.64 |

### Peak memory (GiB, lower is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 14.2 |
| 1k | 14.2 |
| 2k | 14.2 |
| 4k | 14.2 |
| 8k | 14.2 |
| 16k | 14.2 |
| 30k | 14.2 |

### Output bytes per second (B/s, higher is better)

| Context | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 0.5k | 6,088 |
| 1k | 6,254 |
| 2k | 6,397 |
| 4k | 4,347 |
| 8k | 4,168 |
| 16k | 3,947 |
| 30k | 3,399 |

## Concurrency

### Aggregate (tok/s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 168 |
| 2 | 183 |
| 3 | 246 |
| 4 | 241 |

### Per stream (tok/s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 173 |
| 2 | 103 |
| 3 | 89.1 |
| 4 | 74.2 |

### TTFT p50 (s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 0.088 |
| 2 | 0.154 |
| 3 | 0.230 |
| 4 | 0.312 |

### TTFT p95 (s)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 0.092 |
| 2 | 0.180 |
| 3 | 0.297 |
| 4 | 0.545 |

### TPOT (ms)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 5.79 |
| 2 | 9.75 |
| 3 | 11.2 |
| 4 | 13.5 |

### Draft acceptance (%)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 18.2% |
| 2 | 13.6% |
| 3 | 15.1% |
| 4 | 14.2% |

### Tok/verify (τ) (tok/step)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 3.74 |
| 2 | 3.10 |
| 3 | 3.38 |
| 4 | 3.26 |

### Peak memory (GiB)

| Streams | Muse-Glimmer-1.5-30B QAD IQ3_XXS (16 GiB) |
|---|---|
| 1 | 14.2 |
| 2 | 14.2 |
| 3 | 14.2 |
| 4 | 14.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
