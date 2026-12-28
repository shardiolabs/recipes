# Qwen4-35B-A3B UD3.5 across 8, 12, and 16 GiB (RTX 4090 Laptop)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | `qwen4-35b-a3b-ud35-iq2xs-8gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=b068eecc |
| UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | `qwen4-35b-a3b-ud35-q2kxl-8gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (7.28 GiB cap), model_revision=b068eecc |
| UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | `qwen4-35b-a3b-ud35-iq2xs-12gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=b068eecc |
| UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | `qwen4-35b-a3b-ud35-q2kxl-12gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=b068eecc |
| UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | `qwen4-35b-a3b-ud35-iq3s-12gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=b068eecc |
| UD3.5 UD-IQ2_XS 16 GiB (4x32k) | `qwen4-35b-a3b-ud35-iq2xs-16gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop 16 GB, model_revision=b068eecc |
| UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) | `qwen4-35b-a3b-ud35-q2kxl-16gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop 16 GB, model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 90.5 | 64.1 (-29.1%) | 91.7 (+1.4%) | 92.0 (+1.7%) | 68.4 (-24.4%) | 107 (+17.8%) | 93.1 (+2.9%) |
| 2k | 78.2 | 60.5 (-22.6%) | 89.8 (+14.9%) | 89.7 (+14.7%) | 71.4 (-8.6%) | 105 (+34.1%) | 94.9 (+21.4%) |
| 8k | 86.3 | 59.2 (-31.4%) | 86.7 (+0.5%) | 86.6 (+0.4%) | 72.9 (-15.4%) | 98.1 (+13.7%) | 89.7 (+4.0%) |
| 16k | 81.3 | 60.8 (-25.2%) | 81.2 (-0.1%) | 91.4 (+12.4%) | 73.9 (-9.1%) | 100 (+23.2%) | 86.3 (+6.1%) |
| 30k | 77.6 | 60.7 (-21.8%) | 80.8 (+4.1%) | 87.3 (+12.5%) | 76.3 (-1.7%) | 98.2 (+26.5%) | 88.0 (+13.4%) |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 860 | 392 (-54.4%) | 1,407 (+63.5%) | 1,034 (+20.2%) | 484 (-43.7%) | 2,125 (+147.0%) | 1,423 (+65.4%) |
| 2k | 1,077 | 515 (-52.2%) | 1,995 (+85.2%) | 1,348 (+25.2%) | 689 (-36.0%) | 3,456 (+221.0%) | 2,018 (+87.5%) |
| 8k | 1,376 | 647 (-52.9%) | 2,307 (+67.7%) | 1,724 (+25.3%) | 817 (-40.6%) | 4,295 (+212.2%) | 2,427 (+76.4%) |
| 16k | 1,423 | 654 (-54.0%) | 2,245 (+57.8%) | 1,644 (+15.6%) | 801 (-43.7%) | 4,317 (+203.5%) | 2,368 (+66.4%) |
| 30k | 1,310 | 668 (-49.0%) | 2,275 (+73.7%) | 1,628 (+24.4%) | 904 (-31.0%) | 4,099 (+213.0%) | 2,284 (+74.4%) |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 0.576 | 1.29 (+123.9%) | 0.352 (-38.9%) | 0.500 (-13.1%) | 1.04 (+80.0%) | 0.243 (-57.7%) | 0.362 (-37.2%) |
| 2k | 1.88 | 3.93 (+109.1%) | 1.05 (-44.1%) | 1.51 (-19.7%) | 2.97 (+58.2%) | 0.588 (-68.7%) | 1.02 (-45.7%) |
| 8k | 5.81 | 12.6 (+116.3%) | 3.47 (-40.4%) | 4.73 (-18.6%) | 9.79 (+68.5%) | 1.87 (-67.9%) | 3.31 (-43.1%) |
| 16k | 11.2 | 24.7 (+119.7%) | 7.12 (-36.6%) | 9.80 (-12.8%) | 20.0 (+77.6%) | 3.70 (-67.0%) | 6.76 (-39.8%) |
| 30k | 23.1 | 45.2 (+96.0%) | 13.2 (-42.7%) | 18.5 (-19.9%) | 33.4 (+44.9%) | 7.37 (-68.1%) | 13.2 (-42.7%) |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 11.1 | 15.6 (+41.1%) | 10.9 (-1.4%) | 10.9 (-1.6%) | 14.6 (+32.3%) | 9.39 (-15.1%) | 10.7 (-2.8%) |
| 2k | 12.8 | 16.5 (+29.2%) | 11.1 (-12.9%) | 11.2 (-12.9%) | 14.0 (+9.4%) | 9.54 (-25.5%) | 10.5 (-17.7%) |
| 8k | 11.6 | 16.9 (+45.7%) | 11.5 (-0.5%) | 11.5 (-0.4%) | 13.7 (+18.3%) | 10.2 (-12.1%) | 11.2 (-3.8%) |
| 16k | 12.3 | 16.4 (+33.6%) | 12.3 (+0.1%) | 10.9 (-11.1%) | 13.5 (+10.1%) | 9.98 (-18.8%) | 11.6 (-5.8%) |
| 30k | 12.9 | 16.5 (+27.9%) | 12.4 (-3.9%) | 11.5 (-11.1%) | 13.1 (+1.7%) | 10.2 (-21.0%) | 11.4 (-11.8%) |

### Total time (s, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 1.98 | 3.27 (+65.2%) | 1.74 (-12.2%) | 1.88 (-4.9%) | 2.89 (+46.3%) | 1.43 (-27.5%) | 1.71 (-13.5%) |
| 2k | 3.50 | 6.03 (+72.1%) | 2.46 (-29.7%) | 2.92 (-16.5%) | 4.67 (+33.4%) | 1.80 (-48.5%) | 2.38 (-32.2%) |
| 8k | 7.28 | 14.7 (+102.1%) | 5.08 (-30.2%) | 6.25 (-14.2%) | 11.5 (+58.4%) | 3.16 (-56.6%) | 4.71 (-35.3%) |
| 16k | 12.7 | 26.6 (+109.4%) | 8.83 (-30.5%) | 11.2 (-11.9%) | 21.7 (+70.8%) | 4.98 (-60.8%) | 8.24 (-35.2%) |
| 30k | 24.6 | 47.5 (+93.0%) | 14.7 (-40.3%) | 20.1 (-18.5%) | 35.1 (+42.4%) | 8.67 (-64.8%) | 14.7 (-40.5%) |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 6.92 | 6.93 (+0.1%) | 10.5 (+52.4%) | 10.7 (+54.3%) | 10.5 (+51.1%) | 14.1 (+103.1%) | 14.7 (+111.8%) |
| 2k | 6.92 | 6.93 (+0.1%) | 10.5 (+52.4%) | 10.7 (+54.3%) | 10.5 (+51.1%) | 14.1 (+103.1%) | 14.7 (+111.8%) |
| 8k | 6.92 | 6.93 (+0.1%) | 10.5 (+52.4%) | 10.7 (+54.3%) | 10.5 (+51.1%) | 14.1 (+103.1%) | 14.7 (+111.8%) |
| 16k | 6.92 | 6.93 (+0.1%) | 10.5 (+52.4%) | 10.7 (+54.3%) | 10.5 (+51.1%) | 14.1 (+103.1%) | 14.7 (+111.8%) |
| 30k | 6.92 | 6.93 (+0.1%) | 10.5 (+52.4%) | 10.7 (+54.3%) | 10.5 (+51.1%) | 14.1 (+103.1%) | 14.7 (+111.8%) |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 0.5k | 446 | 310 (-30.6%) | 454 (+1.7%) | 448 (+0.4%) | 316 (-29.0%) | 511 (+14.6%) | 449 (+0.8%) |
| 2k | 387 | 305 (-21.1%) | 430 (+11.0%) | 453 (+16.9%) | 368 (-5.0%) | 534 (+37.9%) | 482 (+24.5%) |
| 8k | 432 | 278 (-35.6%) | 402 (-6.9%) | 407 (-5.7%) | 360 (-16.8%) | 470 (+8.9%) | 434 (+0.6%) |
| 16k | 390 | 299 (-23.3%) | 388 (-0.6%) | 439 (+12.5%) | 355 (-8.9%) | 499 (+27.9%) | 425 (+8.8%) |
| 30k | 382 | 301 (-21.2%) | 398 (+4.1%) | 426 (+11.6%) | 383 (+0.3%) | 502 (+31.4%) | 436 (+14.2%) |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 1 | 75.1 | 52.7 (-29.8%) | 88.7 (+18.1%) | 84.4 (+12.3%) | 61.1 (-18.6%) | 104 (+38.8%) | 87.0 (+15.8%) |
| 2 | – | – | – | – | – | 172 | 133 |
| 4 | – | – | – | – | – | 252 | 194 |

### Per stream (tok/s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 1 | 79.6 | 57.6 (-27.6%) | 92.6 (+16.3%) | 89.1 (+11.9%) | 66.8 (-16.1%) | 107 (+35.0%) | 90.8 (+14.1%) |
| 2 | – | – | – | – | – | 90.2 | 71.5 |
| 4 | – | – | – | – | – | 66.8 | 53.3 |

### TTFT p50 (s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 1 | 0.395 | 0.847 (+114.5%) | 0.233 (-41.0%) | 0.330 (-16.3%) | 0.711 (+80.0%) | 0.155 (-60.6%) | 0.244 (-38.2%) |
| 2 | – | – | – | – | – | 0.277 | 0.499 |
| 4 | – | – | – | – | – | 0.547 | 0.936 |

### TTFT p95 (s)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 1 | 0.395 | 0.926 (+134.3%) | 0.249 (-36.9%) | 0.358 (-9.4%) | 0.724 (+83.2%) | 0.157 (-60.3%) | 0.254 (-35.8%) |
| 2 | – | – | – | – | – | 0.313 | 0.593 |
| 4 | – | – | – | – | – | 0.567 | 1.08 |

### TPOT (ms)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 1 | 12.6 | 17.3 (+38.1%) | 10.8 (-14.0%) | 11.2 (-10.6%) | 15.0 (+19.1%) | 9.31 (-25.9%) | 11.0 (-12.3%) |
| 2 | – | – | – | – | – | 11.1 | 14.0 |
| 4 | – | – | – | – | – | 15.0 | 18.8 |

### Peak memory (GiB)

| Streams | UD3.5 UD-IQ2_XS 8 GiB (--moe-cache-mib 4096) | UD3.5 UD-Q2_K_XL 8 GiB (--moe-cache-mib 3968) | UD3.5 UD-IQ2_XS 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-IQ3_S 12 GiB (--moe-cache-mib 7680) | UD3.5 UD-IQ2_XS 16 GiB (4x32k) | UD3.5 UD-Q2_K_XL 16 GiB (4x32k, --moe-cache-mib 10240) |
|---|---|---|---|---|---|---|---|
| 1 | 6.92 | 6.93 (+0.1%) | 10.5 (+52.4%) | 10.7 (+54.3%) | 10.5 (+51.1%) | 14.1 (+103.1%) | 14.7 (+111.8%) |
| 2 | – | – | – | – | – | 14.1 | 14.7 |
| 4 | – | – | – | – | – | 14.1 | 14.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
