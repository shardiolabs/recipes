# Qwen4-35B-A3B UD3.5 UD-Q2_K_XL (12 GiB, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808).

| Series | Model | Measured | Meta |
|---|---|---|---|
| UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | `qwen4-35b-a3b-ud35-q2kxl-12gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=b068eecc |
| UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) | `qwen4-35b-a3b-ud35-q2kxl-12gib` | 2026-12-28 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+e251ff1, gpu=RTX 4090 Laptop (11.28 GiB cap), model_revision=b068eecc |

## Context sweep

### Generation (tok/s, higher is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 92.0 | 75.2 (-18.3%) |
| 2k | 89.7 | 82.8 (-7.7%) |
| 8k | 86.6 | 80.4 (-7.1%) |
| 16k | 91.4 | 80.8 (-11.6%) |
| 30k | 87.3 | 76.1 (-12.8%) |

### Prompt processing (tok/s, higher is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 1,034 | 683 (-34.0%) |
| 2k | 1,348 | 1,227 (-9.0%) |
| 8k | 1,724 | 1,465 (-15.0%) |
| 16k | 1,644 | 1,149 (-30.2%) |
| 30k | 1,628 | 1,004 (-38.3%) |

### Time to first token (s, lower is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 0.500 | 0.757 (+51.4%) |
| 2k | 1.51 | 1.65 (+9.3%) |
| 8k | 4.73 | 5.46 (+15.5%) |
| 16k | 9.80 | 14.1 (+44.3%) |
| 30k | 18.5 | 30.1 (+62.7%) |

### Time per output token (ms, lower is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 10.9 | 13.3 (+22.3%) |
| 2k | 11.2 | 12.1 (+8.4%) |
| 8k | 11.5 | 12.4 (+7.7%) |
| 16k | 10.9 | 12.4 (+13.1%) |
| 30k | 11.5 | 13.1 (+14.7%) |

### Total time (s, lower is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 1.88 | 2.45 (+30.1%) |
| 2k | 2.92 | 3.22 (+10.2%) |
| 8k | 6.25 | 6.96 (+11.3%) |
| 16k | 11.2 | 15.7 (+40.4%) |
| 30k | 20.1 | 31.8 (+58.2%) |

### Peak memory (GiB, lower is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 10.7 | 10.6 (-1.2%) |
| 2k | 10.7 | 10.6 (-1.2%) |
| 8k | 10.7 | 10.6 (-1.2%) |
| 16k | 10.7 | 10.6 (-1.2%) |
| 30k | 10.7 | 10.6 (-1.2%) |

### Output bytes per second (B/s, higher is better)

| Context | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 0.5k | 448 | 366 (-18.3%) |
| 2k | 453 | 407 (-10.0%) |
| 8k | 407 | 378 (-7.1%) |
| 16k | 439 | 389 (-11.3%) |
| 30k | 426 | 372 (-12.8%) |

## Concurrency

### Aggregate (tok/s)

| Streams | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 1 | 84.4 | 69.7 (-17.4%) |

### Per stream (tok/s)

| Streams | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 1 | 89.1 | 75.2 (-15.6%) |

### TTFT p50 (s)

| Streams | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 1 | 0.330 | 0.517 (+56.6%) |

### TTFT p95 (s)

| Streams | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 1 | 0.358 | 0.546 (+52.3%) |

### TPOT (ms)

| Streams | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 1 | 11.2 | 13.3 (+18.4%) |

### Peak memory (GiB)

| Streams | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7808) | UD3.5 UD-Q2_K_XL 12 GiB (--moe-cache-mib 7680) |
|---|---|---|
| 1 | 10.7 | 10.6 (-1.2%) |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
