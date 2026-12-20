# SGLang 1.0.1 NVFP4 (24 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang 1.0.1 NVFP4 (24 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang 1.0.1 NVFP4 (24 GiB) | `cascade3-sglang-nvfp4-24gib` | 2026-12-20 | keystone=0.5.0, engine=sglang-1.0.1, gpu=RTX-PRO-6000-Blackwell-96GB, precision=NVFP4 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 269 |
| 2k | 262 |
| 8k | 238 |
| 16k | 212 |
| 30k | 177 |
| 60k | 132 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 10,165 |
| 2k | 39,216 |
| 8k | 53,846 |
| 16k | 47,174 |
| 30k | 37,292 |
| 60k | 25,303 |

### Time to first token (s, lower is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 0.048 |
| 2k | 0.052 |
| 8k | 0.149 |
| 16k | 0.339 |
| 30k | 0.810 |
| 60k | 2.39 |

### Time per output token (ms, lower is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 3.72 |
| 2k | 3.82 |
| 8k | 4.21 |
| 16k | 4.72 |
| 30k | 5.64 |
| 60k | 7.59 |

### Total time (s, lower is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 0.520 |
| 2k | 0.537 |
| 8k | 0.683 |
| 16k | 0.938 |
| 30k | 1.53 |
| 60k | 3.36 |

### Peak memory (GiB, lower is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 23.8 |
| 2k | 23.8 |
| 8k | 23.8 |
| 16k | 23.8 |
| 30k | 23.8 |
| 60k | 23.8 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 0.5k | 1,205 |
| 2k | 1,110 |
| 8k | 972 |
| 16k | 1,047 |
| 30k | 856 |
| 60k | 605 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 1 | 267 |
| 2 | 266 |
| 4 | 267 |

### Per stream (tok/s)

| Streams | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 1 | 272 |
| 2 | 273 |
| 4 | 272 |

### TTFT p50 (s)

| Streams | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 1 | 0.045 |
| 2 | 1.01 |
| 4 | 2.93 |

### TTFT p95 (s)

| Streams | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 1 | 0.046 |
| 2 | 1.97 |
| 4 | 5.80 |

### TPOT (ms)

| Streams | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 1 | 3.67 |
| 2 | 3.67 |
| 4 | 3.67 |

### Peak memory (GiB)

| Streams | SGLang 1.0.1 NVFP4 (24 GiB) |
|---|---|
| 1 | 23.8 |
| 2 | 23.8 |
| 4 | 23.8 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
