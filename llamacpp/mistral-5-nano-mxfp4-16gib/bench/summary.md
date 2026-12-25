# Mistral-5-Nano MXFP4 16GiB 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Mistral-5-Nano MXFP4 16GiB 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Mistral-5-Nano MXFP4 16GiB 64k | `mistral-5-nano-mxfp4-16gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 5060 Ti |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 21.5 |
| 2k | 23.6 |
| 8k | 21.1 |
| 16k | 19.5 |
| 30k | 15.0 |
| 60k | 21.2 |

### Prompt processing (tok/s, higher is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 218 |
| 2k | 263 |
| 8k | 266 |
| 16k | 272 |
| 30k | 230 |
| 60k | 273 |

### Time to first token (s, lower is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 2.38 |
| 2k | 7.80 |
| 8k | 30.0 |
| 16k | 59.7 |
| 30k | 131 |
| 60k | 223 |

### Time per output token (ms, lower is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 46.5 |
| 2k | 42.3 |
| 8k | 47.3 |
| 16k | 51.2 |
| 30k | 66.8 |
| 60k | 47.1 |

### Total time (s, lower is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 8.18 |
| 2k | 13.0 |
| 8k | 36.0 |
| 16k | 66.2 |
| 30k | 139 |
| 60k | 228 |

### Peak memory (GiB, lower is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 9.82 |
| 2k | 9.82 |
| 8k | 9.82 |
| 16k | 9.82 |
| 30k | 9.82 |
| 60k | 9.83 |

### Output bytes per second (B/s, higher is better)

| Context | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 0.5k | 116 |
| 2k | 120 |
| 8k | 109 |
| 16k | 107 |
| 30k | 78.5 |
| 60k | 109 |

## Concurrency

### Aggregate (tok/s)

| Streams | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 1 | 22.5 |
| 2 | 29.3 |

### Per stream (tok/s)

| Streams | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 1 | 23.8 |
| 2 | 15.8 |

### TTFT p50 (s)

| Streams | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 1 | 1.31 |
| 2 | 2.58 |

### TTFT p95 (s)

| Streams | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 1 | 1.33 |
| 2 | 2.65 |

### TPOT (ms)

| Streams | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 1 | 42.0 |
| 2 | 63.4 |

### Peak memory (GiB)

| Streams | Mistral-5-Nano MXFP4 16GiB 64k |
|---|---|
| 1 | 9.83 |
| 2 | 9.83 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
