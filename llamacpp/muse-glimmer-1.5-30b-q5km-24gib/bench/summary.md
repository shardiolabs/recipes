# Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) | `muse-glimmer-15-30b-q5km-24gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+237d044, gpu=RTX PRO 6000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 1,120 |
| 1k | 1,107 |
| 2k | 1,094 |
| 4k | 785 |
| 8k | 768 |
| 16k | 700 |
| 30k | 686 |

### Prompt processing (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 3,000 |
| 1k | 3,302 |
| 2k | 3,447 |
| 4k | 3,689 |
| 8k | 3,861 |
| 16k | 3,932 |
| 30k | 3,867 |

### Time to first token (s, lower is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 0.167 |
| 1k | 0.302 |
| 2k | 0.598 |
| 4k | 1.09 |
| 8k | 2.07 |
| 16k | 4.08 |
| 30k | 7.82 |

### Time per output token (ms, lower is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 0.893 |
| 1k | 0.903 |
| 2k | 0.914 |
| 4k | 1.27 |
| 8k | 1.30 |
| 16k | 1.43 |
| 30k | 1.46 |

### Total time (s, lower is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 0.280 |
| 1k | 0.418 |
| 2k | 0.714 |
| 4k | 1.25 |
| 8k | 2.23 |
| 16k | 4.26 |
| 30k | 8.02 |

### Peak memory (GiB, lower is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 20.6 |
| 1k | 20.6 |
| 2k | 20.6 |
| 4k | 20.6 |
| 8k | 20.6 |
| 16k | 20.6 |
| 30k | 20.6 |

### Output bytes per second (B/s, higher is better)

| Context | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 0.5k | 6,093 |
| 1k | 6,189 |
| 2k | 6,265 |
| 4k | 4,424 |
| 8k | 4,145 |
| 16k | 3,993 |
| 30k | 3,739 |

## Concurrency

### Aggregate (tok/s)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 166 |
| 2 | 184 |

### Per stream (tok/s)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 172 |
| 2 | 95.7 |

### TTFT p50 (s)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 0.099 |
| 2 | 0.171 |

### TTFT p95 (s)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 0.105 |
| 2 | 0.224 |

### TPOT (ms)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 5.83 |
| 2 | 10.5 |

### Draft acceptance (%)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 16.5% |
| 2 | 12.6% |

### Tok/verify (τ) (tok/step)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 3.51 |
| 2 | 2.93 |

### Peak memory (GiB)

| Streams | Muse-Glimmer-1.5-30B UD-Q5_K_M (24 GiB) |
|---|---|
| 1 | 20.6 |
| 2 | 20.6 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
