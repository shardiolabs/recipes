# Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) | `hy41-flash-iq3s-gb10` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-b65472f, gpu=NVIDIA GB10 |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 21.3 |
| 2k | 20.7 |
| 8k | 20.2 |
| 16k | 19.0 |
| 30k | 17.0 |
| 60k | 13.5 |
| 110k | 10.4 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 544 |
| 2k | 601 |
| 8k | 593 |
| 16k | 563 |
| 30k | 562 |
| 60k | 539 |
| 110k | 497 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 0.933 |
| 2k | 3.37 |
| 8k | 13.4 |
| 16k | 28.4 |
| 30k | 53.5 |
| 60k | 112 |
| 110k | 223 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 46.9 |
| 2k | 48.3 |
| 8k | 49.5 |
| 16k | 52.5 |
| 30k | 58.9 |
| 60k | 73.9 |
| 110k | 96.4 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 6.89 |
| 2k | 9.51 |
| 8k | 19.7 |
| 16k | 35.1 |
| 30k | 61.0 |
| 60k | 122 |
| 110k | 235 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 110 |
| 2k | 110 |
| 8k | 110 |
| 16k | 110 |
| 30k | 110 |
| 60k | 110 |
| 110k | 110 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 0.5k | 105 |
| 2k | 108 |
| 8k | 96.6 |
| 16k | 93.7 |
| 30k | 84.0 |
| 60k | 64.9 |
| 110k | 54.5 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 1 | 21.2 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 1 | 21.4 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 1 | 0.351 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 1 | 0.361 |

### TPOT (ms)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 1 | 46.7 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (1x GB10, 1x131k) |
|---|---|
| 1 | 110 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
