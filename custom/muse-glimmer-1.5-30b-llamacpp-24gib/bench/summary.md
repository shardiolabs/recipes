# llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) | `muse-glimmer-15-30b-llamacpp-24gib` | 2026-12-18 | keystone=0.5.0, engine=llamacpp-pr35154, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 175 |
| 2k | 162 |
| 8k | 153 |
| 16k | 144 |
| 30k | 147 |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 2,535 |
| 2k | 3,238 |
| 8k | 3,954 |
| 16k | 4,196 |
| 30k | 4,149 |

### Time to first token (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 0.196 |
| 2k | 0.624 |
| 8k | 2.02 |
| 16k | 3.83 |
| 30k | 7.26 |

### Time per output token (ms, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 5.70 |
| 2k | 6.15 |
| 8k | 6.53 |
| 16k | 6.94 |
| 30k | 6.78 |

### Total time (s, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 0.920 |
| 2k | 1.42 |
| 8k | 2.86 |
| 16k | 4.71 |
| 30k | 8.21 |

### Peak memory (GiB, lower is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 21.0 |
| 2k | 21.0 |
| 8k | 21.0 |
| 16k | 21.0 |
| 30k | 21.0 |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 0.5k | 884 |
| 2k | 820 |
| 8k | 788 |
| 16k | 723 |
| 30k | 781 |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 173 |
| 2 | 282 |
| 4 | 196 |

### Per stream (tok/s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 181 |
| 2 | 149 |
| 4 | 55.7 |

### TTFT p50 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 0.137 |
| 2 | 0.160 |
| 4 | 0.206 |

### TTFT p95 (s)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 0.143 |
| 2 | 0.207 |
| 4 | 0.229 |

### TPOT (ms)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 5.52 |
| 2 | 6.72 |
| 4 | 18.0 |

### Draft acceptance (%)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 15.2% |
| 2 | 15.9% |
| 4 | 15.5% |

### Peak memory (GiB)

| Streams | llama.cpp Q4_K + DFlash-2 (24 GiB, 4x32k) |
|---|---|
| 1 | 21.0 |
| 2 | 21.0 |
| 4 | 21.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
