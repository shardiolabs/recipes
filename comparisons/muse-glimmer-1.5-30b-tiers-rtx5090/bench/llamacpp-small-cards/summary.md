# Muse-Glimmer-1.5-30B — small cards (8, 12, 16 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with 8 GiB (ngl 14).

| Series | Model | Measured | Meta |
|---|---|---|---|
| 8 GiB (ngl 14) | `muse-glimmer-15-30b-llamacpp-8gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| 12 GiB (ngl 28) | `muse-glimmer-15-30b-llamacpp-12gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| 16 GiB (ngl 40) | `muse-glimmer-15-30b-llamacpp-16gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 10.4 | 15.5 (+48.0%) | 35.2 (+236.9%) |
| 2k | 11.4 | 14.9 (+30.6%) | 29.6 (+159.9%) |
| 8k | 9.84 | 13.2 (+34.0%) | 28.6 (+191.0%) |
| 16k | 9.74 | 13.6 (+39.3%) | 27.4 (+181.1%) |
| 30k | 9.31 | 14.4 (+54.5%) | 28.2 (+202.8%) |

### Prompt processing (tok/s, higher is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 448 | 573 (+27.8%) | 1,018 (+127.1%) |
| 2k | 702 | 873 (+24.4%) | 1,513 (+115.7%) |
| 8k | 849 | 1,037 (+22.1%) | 1,803 (+112.4%) |
| 16k | 873 | 1,083 (+23.9%) | 1,853 (+112.1%) |
| 30k | 801 | 1,094 (+36.6%) | 1,881 (+134.8%) |

### Time to first token (s, lower is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 1.09 | 0.856 (-21.8%) | 0.482 (-56.0%) |
| 2k | 2.89 | 2.32 (-19.6%) | 1.34 (-53.6%) |
| 8k | 9.50 | 7.78 (-18.0%) | 4.47 (-52.9%) |
| 16k | 18.5 | 14.9 (-19.3%) | 8.71 (-52.8%) |
| 30k | 37.8 | 27.6 (-26.9%) | 16.1 (-57.5%) |

### Time per output token (ms, lower is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 95.9 | 64.7 (-32.5%) | 28.5 (-70.3%) |
| 2k | 87.9 | 67.6 (-23.1%) | 34.6 (-60.7%) |
| 8k | 102 | 75.9 (-25.4%) | 35.2 (-65.4%) |
| 16k | 103 | 73.7 (-28.2%) | 36.8 (-64.2%) |
| 30k | 107 | 69.7 (-35.2%) | 35.6 (-66.8%) |

### Total time (s, lower is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 13.3 | 9.07 (-31.6%) | 4.10 (-69.1%) |
| 2k | 14.1 | 10.9 (-22.4%) | 5.73 (-59.3%) |
| 8k | 22.4 | 17.4 (-22.3%) | 8.94 (-60.1%) |
| 16k | 31.5 | 24.3 (-23.0%) | 13.4 (-57.5%) |
| 30k | 51.5 | 36.5 (-29.1%) | 20.6 (-60.0%) |

### Peak memory (GiB, lower is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) |
| 2k | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) |
| 8k | 7.51 | 11.0 (+46.7%) | 14.2 (+88.5%) |
| 16k | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) |
| 30k | 7.27 | 11.3 (+55.1%) | 14.2 (+94.9%) |

### Output bytes per second (B/s, higher is better)

| Context | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 0.5k | 54.3 | 80.8 (+48.8%) | 183 (+236.5%) |
| 2k | 55.5 | 74.5 (+34.1%) | 146 (+162.5%) |
| 8k | 50.2 | 65.9 (+31.4%) | 143 (+185.7%) |
| 16k | 49.1 | 67.0 (+36.3%) | 137 (+178.2%) |
| 30k | 46.5 | 71.4 (+53.5%) | 138 (+196.5%) |

## Concurrency

### Aggregate (tok/s)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 12.3 | 19.9 (+61.2%) | 35.9 (+191.6%) |
| 2 | – | 15.4 | 35.3 |

### Per stream (tok/s)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 13.0 | 21.1 (+62.6%) | 38.0 (+192.7%) |
| 2 | – | 8.23 | 18.5 |

### TTFT p50 (s)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 1.05 | 0.766 (-27.4%) | 0.405 (-61.6%) |
| 2 | – | 1.21 | 0.592 |

### TTFT p95 (s)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 1.11 | 0.768 (-30.7%) | 0.406 (-63.4%) |
| 2 | – | 1.44 | 0.656 |

### TPOT (ms)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 82.0 | 50.5 (-38.4%) | 27.2 (-66.9%) |
| 2 | – | 122 | 54.0 |

### Draft acceptance (%)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 15.6% | 19.1% (+22.5%) | 16.2% (+4.0%) |
| 2 | – | 12.9% | 14.3% |

### Peak memory (GiB)

| Streams | 8 GiB (ngl 14) | 12 GiB (ngl 28) | 16 GiB (ngl 40) |
|---|---|---|---|
| 1 | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) |
| 2 | – | 11.0 | 14.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
