# Muse-Glimmer-1.5-30B INT4 + DFlash-2 on TensorFold (24–32 GiB GPU)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with TensorFold PR#10942 (INT4+DF2, C1, 65k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| TensorFold PR#10942 (INT4+DF2, C1, 65k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=tensorfold-1.4.7+pr10942, gpu=RTX-PRO-6000-Blackwell-96GB, tier=32gib, quant=fractional_q4 |
| TensorFold PR#10942 (INT4 plain, C1-C8, 65k) | `muse-glimmer-1.5-30b` | 2026-12-20 | engine=tensorfold-1.4.7+pr10942, gpu=RTX-PRO-6000-Blackwell-96GB, tier=32gib, quant=fractional_q4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 202 | 83.9 (-58.5%) |
| 2k | 155 | 72.9 (-53.1%) |
| 8k | 141 | 67.3 (-52.3%) |
| 16k | 128 | 61.1 (-52.2%) |
| 30k | 103 | 52.5 (-49.0%) |
| 60k | 78.1 | 37.2 (-52.4%) |

### Prompt processing (tok/s, higher is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 3,848 | 3,488 (-9.4%) |
| 2k | 4,157 | 4,142 (-0.3%) |
| 8k | 4,269 | 4,298 (+0.7%) |
| 16k | 3,938 | 3,982 (+1.1%) |
| 30k | 3,589 | 3,613 (+0.7%) |
| 60k | 2,993 | 2,995 (+0.0%) |

### Time to first token (s, lower is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 0.129 | 0.143 (+11.4%) |
| 2k | 0.491 | 0.495 (+0.8%) |
| 8k | 1.87 | 1.86 (-0.6%) |
| 16k | 4.06 | 4.03 (-0.8%) |
| 30k | 8.43 | 8.37 (-0.7%) |
| 60k | 20.3 | 20.3 (-0.0%) |

### Time per output token (ms, lower is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 4.95 | 11.9 (+141.0%) |
| 2k | 6.44 | 13.7 (+113.0%) |
| 8k | 7.08 | 14.9 (+109.9%) |
| 16k | 7.82 | 16.4 (+109.4%) |
| 30k | 9.71 | 19.0 (+96.0%) |
| 60k | 12.8 | 26.9 (+110.2%) |

### Total time (s, lower is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 0.743 | 1.64 (+121.5%) |
| 2k | 1.29 | 2.22 (+72.5%) |
| 8k | 2.76 | 3.73 (+35.0%) |
| 16k | 5.05 | 6.09 (+20.6%) |
| 30k | 9.66 | 10.8 (+11.3%) |
| 60k | 21.8 | 23.6 (+8.4%) |

### Peak memory (GiB, lower is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 17.4 | 22.0 (+26.6%) |
| 2k | 17.4 | 22.0 (+26.6%) |
| 8k | 17.4 | 22.0 (+26.6%) |
| 16k | 17.4 | 22.0 (+26.6%) |
| 30k | 17.4 | 22.0 (+26.6%) |
| 60k | 17.4 | 22.0 (+26.6%) |

### Output bytes per second (B/s, higher is better)

| Context | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 0.5k | 1,016 | 431 (-57.5%) |
| 2k | 802 | 368 (-54.1%) |
| 8k | 750 | 347 (-53.7%) |
| 16k | 624 | 306 (-50.9%) |
| 30k | 522 | 264 (-49.4%) |
| 60k | 401 | 194 (-51.6%) |

## Concurrency

### Aggregate (tok/s)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 227 | 84.0 (-63.0%) |
| 2 | – | 154 |
| 4 | – | 262 |
| 8 | – | 406 |

### Per stream (tok/s)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 231 | 85.0 (-63.2%) |
| 2 | – | 77.4 |
| 4 | – | 66.3 |
| 8 | – | 51.5 |

### TTFT p50 (s)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 0.068 | 0.081 (+19.2%) |
| 2 | – | 0.066 |
| 4 | – | 0.097 |
| 8 | – | 0.165 |

### TTFT p95 (s)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 0.086 | 0.082 (-5.0%) |
| 2 | – | 0.127 |
| 4 | – | 0.101 |
| 8 | – | 0.166 |

### TPOT (ms)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 4.33 | 11.8 (+172.0%) |
| 2 | – | 12.9 |
| 4 | – | 15.1 |
| 8 | – | 19.4 |

### Draft acceptance (%)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 32.0% | – |
| 2 | – | – |
| 4 | – | – |
| 8 | – | – |

### Peak memory (GiB)

| Streams | TensorFold PR#10942 (INT4+DF2, C1, 65k) | TensorFold PR#10942 (INT4 plain, C1-C8, 65k) |
|---|---|---|
| 1 | 17.4 | 22.0 (+26.6%) |
| 2 | – | 22.0 |
| 4 | – | 22.0 |
| 8 | – | 22.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
