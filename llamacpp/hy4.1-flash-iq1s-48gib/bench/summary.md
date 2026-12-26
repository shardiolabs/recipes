# Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) | `hy41-flash-iq1s-48gib` | 2026-12-26 | keystone=0.6.0, engine=llamacpp-b65472f, gpu=NVIDIA RTX 6000 Ada Generation |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 64.2 |
| 2k | 62.7 |
| 8k | 60.4 |
| 16k | 58.0 |
| 30k | 54.5 |
| 60k | 48.0 |
| 110k | 36.0 |

### Prompt processing (tok/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 1,725 |
| 2k | 1,916 |
| 8k | 1,883 |
| 16k | 1,743 |
| 30k | 1,744 |
| 60k | 1,665 |
| 110k | 1,536 |

### Time to first token (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 0.295 |
| 2k | 1.05 |
| 8k | 4.26 |
| 16k | 9.18 |
| 30k | 17.3 |
| 60k | 36.3 |
| 110k | 72.0 |

### Time per output token (ms, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 15.6 |
| 2k | 15.9 |
| 8k | 16.6 |
| 16k | 17.2 |
| 30k | 18.4 |
| 60k | 20.8 |
| 110k | 27.8 |

### Total time (s, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 2.27 |
| 2k | 3.08 |
| 8k | 6.37 |
| 16k | 11.4 |
| 30k | 19.6 |
| 60k | 39.0 |
| 110k | 75.5 |

### Peak memory (GiB, lower is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 38.8 |
| 2k | 38.8 |
| 8k | 38.8 |
| 16k | 38.8 |
| 30k | 38.8 |
| 60k | 38.8 |
| 110k | 38.8 |

### Output bytes per second (B/s, higher is better)

| Context | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 0.5k | 346 |
| 2k | 325 |
| 8k | 311 |
| 16k | 324 |
| 30k | 284 |
| 60k | 256 |
| 110k | 196 |

## Concurrency

### Aggregate (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 64.2 |

### Per stream (tok/s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 65.1 |

### TTFT p50 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.115 |

### TTFT p95 (s)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 0.118 |

### TPOT (ms)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 15.4 |

### Peak memory (GiB)

| Streams | Hy4.1-Flash AtomicChat GSQ-RCO IQ1_S (48 GiB All-GPU, 1x131k) |
|---|---|
| 1 | 38.8 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
