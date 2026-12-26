# Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) | `hy41-flash-iq4xs-96gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-9835ebd, gpu=NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 76.5 |
| 2k | 75.0 |
| 8k | 71.7 |
| 16k | 68.0 |
| 30k | 61.7 |
| 60k | 52.1 |
| 110k | 41.3 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 1,880 |
| 2k | 2,149 |
| 8k | 2,166 |
| 16k | 2,046 |
| 30k | 2,058 |
| 60k | 1,957 |
| 110k | 1,787 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 0.270 |
| 2k | 0.948 |
| 8k | 3.68 |
| 16k | 7.80 |
| 30k | 14.7 |
| 60k | 30.9 |
| 110k | 62.0 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 13.1 |
| 2k | 13.3 |
| 8k | 13.9 |
| 16k | 14.7 |
| 30k | 16.2 |
| 60k | 19.2 |
| 110k | 24.2 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 1.93 |
| 2k | 2.65 |
| 8k | 5.45 |
| 16k | 9.67 |
| 30k | 16.7 |
| 60k | 33.4 |
| 110k | 65.1 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 84.7 |
| 2k | 84.7 |
| 8k | 84.7 |
| 16k | 84.7 |
| 30k | 84.7 |
| 60k | 84.7 |
| 110k | 84.7 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 384 |
| 2k | 390 |
| 8k | 353 |
| 16k | 337 |
| 30k | 331 |
| 60k | 254 |
| 110k | 215 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 76.4 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 77.6 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.115 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.119 |

### TPOT (ms)

| Streams | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 12.9 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash Xylolabs IQ4_XS Vision (96 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 84.7 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
