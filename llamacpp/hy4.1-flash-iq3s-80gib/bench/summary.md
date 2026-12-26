# Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) | `hy41-flash-iq3s-80gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-b65472f, gpu=NVIDIA A100-SXM4-80GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 48.4 |
| 2k | 47.5 |
| 8k | 45.9 |
| 16k | 43.3 |
| 30k | 39.8 |
| 60k | 34.0 |
| 110k | 26.9 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 986 |
| 2k | 1,044 |
| 8k | 1,064 |
| 16k | 1,031 |
| 30k | 1,019 |
| 60k | 1,009 |
| 110k | 883 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 0.510 |
| 2k | 1.96 |
| 8k | 7.56 |
| 16k | 15.6 |
| 30k | 29.5 |
| 60k | 59.8 |
| 110k | 125 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 20.7 |
| 2k | 21.0 |
| 8k | 21.8 |
| 16k | 23.1 |
| 30k | 25.1 |
| 60k | 29.4 |
| 110k | 37.1 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 3.13 |
| 2k | 4.63 |
| 8k | 10.3 |
| 16k | 18.5 |
| 30k | 32.7 |
| 60k | 63.5 |
| 110k | 130 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 70.9 |
| 2k | 70.9 |
| 8k | 70.9 |
| 16k | 70.9 |
| 30k | 70.9 |
| 60k | 70.9 |
| 110k | 70.9 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 239 |
| 2k | 241 |
| 8k | 226 |
| 16k | 211 |
| 30k | 193 |
| 60k | 160 |
| 110k | 139 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 48.3 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 49.2 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.205 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.209 |

### TPOT (ms)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 20.3 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash Xylolabs IQ3_S Vision (80 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 70.9 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
