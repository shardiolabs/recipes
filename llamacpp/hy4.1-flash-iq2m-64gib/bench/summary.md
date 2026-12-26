# Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) | `hy41-flash-iq2m-64gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-9835ebd, gpu=NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 73.3 |
| 2k | 72.0 |
| 8k | 69.1 |
| 16k | 65.4 |
| 30k | 59.6 |
| 60k | 50.5 |
| 110k | 40.3 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 1,742 |
| 2k | 1,988 |
| 8k | 1,987 |
| 16k | 1,874 |
| 30k | 1,885 |
| 60k | 1,793 |
| 110k | 1,647 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 0.294 |
| 2k | 1.02 |
| 8k | 4.03 |
| 16k | 8.52 |
| 30k | 16.0 |
| 60k | 33.7 |
| 110k | 67.3 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 13.6 |
| 2k | 13.9 |
| 8k | 14.5 |
| 16k | 15.3 |
| 30k | 16.8 |
| 60k | 19.8 |
| 110k | 24.8 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 2.03 |
| 2k | 2.78 |
| 8k | 5.87 |
| 16k | 10.5 |
| 30k | 18.2 |
| 60k | 36.2 |
| 110k | 70.4 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 56.1 |
| 2k | 56.1 |
| 8k | 56.1 |
| 16k | 56.1 |
| 30k | 56.1 |
| 60k | 56.1 |
| 110k | 56.1 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 364 |
| 2k | 382 |
| 8k | 334 |
| 16k | 318 |
| 30k | 312 |
| 60k | 248 |
| 110k | 211 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 73.2 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 74.5 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.131 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.132 |

### TPOT (ms)

| Streams | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 13.4 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash Xylolabs IQ2_M Vision (64 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 56.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
