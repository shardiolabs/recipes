# Muse-Glimmer-1.5-30B Q8_0 (48 GiB)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Muse-Glimmer-1.5-30B Q8_0 (48 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Muse-Glimmer-1.5-30B Q8_0 (48 GiB) | `muse-glimmer-15-30b-q8-48gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+237d044, gpu=RTX PRO 6000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 1,005 |
| 1k | 1,000 |
| 2k | 988 |
| 4k | 684 |
| 8k | 673 |
| 16k | 596 |
| 30k | 576 |
| 60k | 559 |

### Prompt processing (tok/s, higher is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 2,855 |
| 1k | 3,481 |
| 2k | 3,298 |
| 4k | 3,806 |
| 8k | 4,030 |
| 16k | 4,088 |
| 30k | 3,995 |
| 60k | 3,766 |

### Time to first token (s, lower is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 0.174 |
| 1k | 0.287 |
| 2k | 0.609 |
| 4k | 1.05 |
| 8k | 2.00 |
| 16k | 3.91 |
| 30k | 7.56 |
| 60k | 16.1 |

### Time per output token (ms, lower is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 0.995 |
| 1k | 1.000 |
| 2k | 1.01 |
| 4k | 1.46 |
| 8k | 1.49 |
| 16k | 1.68 |
| 30k | 1.74 |
| 60k | 1.79 |

### Total time (s, lower is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 0.301 |
| 1k | 0.415 |
| 2k | 0.738 |
| 4k | 1.24 |
| 8k | 2.19 |
| 16k | 4.13 |
| 30k | 7.78 |
| 60k | 16.4 |

### Peak memory (GiB, lower is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 33.7 |
| 1k | 33.7 |
| 2k | 33.7 |
| 4k | 33.7 |
| 8k | 33.7 |
| 16k | 33.7 |
| 30k | 33.7 |
| 60k | 33.7 |

### Output bytes per second (B/s, higher is better)

| Context | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 0.5k | 5,471 |
| 1k | 5,553 |
| 2k | 5,655 |
| 4k | 3,856 |
| 8k | 3,633 |
| 16k | 3,471 |
| 30k | 3,132 |
| 60k | 3,174 |

## Concurrency

### Aggregate (tok/s)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 125 |
| 2 | 154 |
| 3 | 219 |
| 4 | 209 |

### Per stream (tok/s)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 130 |
| 2 | 80.4 |
| 3 | 89.4 |
| 4 | 59.0 |

### TTFT p50 (s)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 0.119 |
| 2 | 0.222 |
| 3 | 0.331 |
| 4 | 0.335 |

### TTFT p95 (s)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 0.146 |
| 2 | 0.250 |
| 3 | 0.416 |
| 4 | 2.56 |

### TPOT (ms)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 7.71 |
| 2 | 12.4 |
| 3 | 11.2 |
| 4 | 16.9 |

### Draft acceptance (%)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 16.2% |
| 2 | 13.2% |
| 3 | 17.3% |
| 4 | 13.7% |

### Tok/verify (τ) (tok/step)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 3.47 |
| 2 | 3.01 |
| 3 | 3.87 |
| 4 | 3.10 |

### Peak memory (GiB)

| Streams | Muse-Glimmer-1.5-30B Q8_0 (48 GiB) |
|---|---|
| 1 | 33.7 |
| 2 | 33.7 |
| 3 | 33.7 |
| 4 | 33.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
