# Muse-Glimmer-1.5-30B llama.cpp Q4_K + DFlash-2 across VRAM tiers (8-32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | `muse-glimmer-15-30b-llamacpp-8gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | `muse-glimmer-15-30b-llamacpp-12gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | `muse-glimmer-15-30b-llamacpp-16gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | `muse-glimmer-15-30b-llamacpp-24gib` | 2026-12-18 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |
| llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) | `muse-glimmer-15-30b-llamacpp-32gib` | 2026-12-19 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 10.4 | 15.5 (+48.0%) | 35.2 (+236.9%) | 175 (+1578.7%) | 184 (+1656.2%) |
| 2k | 11.4 | 14.9 (+30.6%) | 29.6 (+159.9%) | 162 (+1327.9%) | 173 (+1417.5%) |
| 8k | 9.84 | 13.2 (+34.0%) | 28.6 (+191.0%) | 153 (+1457.3%) | 152 (+1441.5%) |
| 16k | 9.74 | 13.6 (+39.3%) | 27.4 (+181.1%) | 144 (+1378.7%) | 155 (+1491.3%) |
| 30k | 9.31 | 14.4 (+54.5%) | 28.2 (+202.8%) | 147 (+1483.8%) | 153 (+1543.1%) |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 448 | 573 (+27.8%) | 1,018 (+127.1%) | 2,535 (+465.4%) | 2,498 (+457.1%) |
| 2k | 702 | 873 (+24.4%) | 1,513 (+115.7%) | 3,238 (+361.4%) | 3,281 (+367.7%) |
| 8k | 849 | 1,037 (+22.1%) | 1,803 (+112.4%) | 3,954 (+365.8%) | 3,952 (+365.6%) |
| 16k | 873 | 1,083 (+23.9%) | 1,853 (+112.1%) | 4,196 (+380.4%) | 4,181 (+378.6%) |
| 30k | 801 | 1,094 (+36.6%) | 1,881 (+134.8%) | 4,149 (+418.1%) | 4,066 (+407.7%) |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 1.09 | 0.856 (-21.8%) | 0.482 (-56.0%) | 0.196 (-82.1%) | 0.200 (-81.7%) |
| 2k | 2.89 | 2.32 (-19.6%) | 1.34 (-53.6%) | 0.624 (-78.4%) | 0.612 (-78.8%) |
| 8k | 9.50 | 7.78 (-18.0%) | 4.47 (-52.9%) | 2.02 (-78.8%) | 2.05 (-78.4%) |
| 16k | 18.5 | 14.9 (-19.3%) | 8.71 (-52.8%) | 3.83 (-79.3%) | 3.86 (-79.1%) |
| 30k | 37.8 | 27.6 (-26.9%) | 16.1 (-57.5%) | 7.26 (-80.8%) | 7.43 (-80.4%) |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 95.9 | 64.7 (-32.5%) | 28.5 (-70.3%) | 5.70 (-94.1%) | 5.45 (-94.3%) |
| 2k | 87.9 | 67.6 (-23.1%) | 34.6 (-60.7%) | 6.15 (-93.0%) | 5.79 (-93.4%) |
| 8k | 102 | 75.9 (-25.4%) | 35.2 (-65.4%) | 6.53 (-93.6%) | 6.59 (-93.5%) |
| 16k | 103 | 73.7 (-28.2%) | 36.8 (-64.2%) | 6.94 (-93.2%) | 6.45 (-93.7%) |
| 30k | 107 | 69.7 (-35.2%) | 35.6 (-66.8%) | 6.78 (-93.7%) | 6.54 (-93.9%) |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 13.3 | 9.07 (-31.6%) | 4.10 (-69.1%) | 0.920 (-93.1%) | 0.892 (-93.3%) |
| 2k | 14.1 | 10.9 (-22.4%) | 5.73 (-59.3%) | 1.42 (-89.9%) | 1.33 (-90.5%) |
| 8k | 22.4 | 17.4 (-22.3%) | 8.94 (-60.1%) | 2.86 (-87.3%) | 2.90 (-87.1%) |
| 16k | 31.5 | 24.3 (-23.0%) | 13.4 (-57.5%) | 4.71 (-85.0%) | 4.65 (-85.3%) |
| 30k | 51.5 | 36.5 (-29.1%) | 20.6 (-60.0%) | 8.21 (-84.1%) | 8.24 (-84.0%) |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) | 21.0 (+189.5%) | 24.4 (+235.1%) |
| 2k | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) | 21.0 (+189.5%) | 24.4 (+235.1%) |
| 8k | 7.51 | 11.0 (+46.7%) | 14.2 (+88.5%) | 21.0 (+180.0%) | 24.4 (+224.1%) |
| 16k | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) | 21.0 (+189.5%) | 24.4 (+235.1%) |
| 30k | 7.27 | 11.3 (+55.1%) | 14.2 (+94.9%) | 21.0 (+189.5%) | 24.4 (+235.1%) |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 0.5k | 54.3 | 80.8 (+48.8%) | 183 (+236.5%) | 884 (+1527.7%) | 893 (+1544.4%) |
| 2k | 55.5 | 74.5 (+34.1%) | 146 (+162.5%) | 820 (+1376.8%) | 852 (+1433.7%) |
| 8k | 50.2 | 65.9 (+31.4%) | 143 (+185.7%) | 788 (+1471.2%) | 761 (+1415.7%) |
| 16k | 49.1 | 67.0 (+36.3%) | 137 (+178.2%) | 723 (+1372.1%) | 740 (+1405.4%) |
| 30k | 46.5 | 71.4 (+53.5%) | 138 (+196.5%) | 781 (+1578.3%) | 774 (+1563.5%) |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 12.3 | 19.9 (+61.2%) | 35.9 (+191.6%) | 173 (+1304.3%) | 166 (+1246.4%) |
| 2 | – | 15.4 | 35.3 | 282 | 272 |
| 4 | – | – | – | 196 | 193 |
| 8 | – | – | – | – | 301 |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 13.0 | 21.1 (+62.6%) | 38.0 (+192.7%) | 181 (+1294.3%) | 175 (+1248.1%) |
| 2 | – | 8.23 | 18.5 | 149 | 148 |
| 4 | – | – | – | 55.7 | 53.6 |
| 8 | – | – | – | – | 46.4 |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 1.05 | 0.766 (-27.4%) | 0.405 (-61.6%) | 0.137 (-87.0%) | 0.150 (-85.8%) |
| 2 | – | 1.21 | 0.592 | 0.160 | 0.179 |
| 4 | – | – | – | 0.206 | 0.267 |
| 8 | – | – | – | – | 0.298 |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 1.11 | 0.768 (-30.7%) | 0.406 (-63.4%) | 0.143 (-87.1%) | 0.166 (-85.1%) |
| 2 | – | 1.44 | 0.656 | 0.207 | 0.272 |
| 4 | – | – | – | 0.229 | 0.285 |
| 8 | – | – | – | – | 0.448 |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 82.0 | 50.5 (-38.4%) | 27.2 (-66.9%) | 5.52 (-93.3%) | 5.71 (-93.0%) |
| 2 | – | 122 | 54.0 | 6.72 | 6.75 |
| 4 | – | – | – | 18.0 | 18.6 |
| 8 | – | – | – | – | 21.5 |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 15.6% | 19.1% (+22.5%) | 16.2% (+4.0%) | 15.2% (-2.8%) | 14.6% (-6.3%) |
| 2 | – | 12.9% | 14.3% | 15.9% | 15.9% |
| 4 | – | – | – | 15.5% | 14.9% |
| 8 | – | – | – | – | 14.8% |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (8 GiB, ngl=14, 1x32k) | llama.cpp Q4_K + DFlash-2 (12 GiB, ngl=28, 2x32k) | llama.cpp Q4_K + DFlash-2 (16 GiB, ngl=40, 2x32k) | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | llama.cpp Q4_K + DFlash-2 (32 GiB, F16 KV, 8x32k) |
|---|---|---|---|---|---|
| 1 | 7.27 | 11.0 (+51.7%) | 14.2 (+94.9%) | 21.0 (+189.5%) | 24.4 (+235.1%) |
| 2 | – | 11.0 | 14.2 | 21.0 | 24.4 |
| 4 | – | – | – | 21.0 | 24.4 |
| 8 | – | – | – | – | 24.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
