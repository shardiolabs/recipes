# Qwen4-35B-A3B ggml-org Q4_K_M (24 GiB, 4x32k, llama.cpp)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with ggml-org Q4_K_M 24 GiB (4x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| ggml-org Q4_K_M 24 GiB (4x32k) | `qwen4-35b-a3b-q4km-24gib` | 2026-12-25 | keystone=0.6.0, engine=llamacpp-1.2.0-dev+0376b39, gpu=RTX 3090 24 GB, model_revision=3491e7cd |

## Context sweep

### Generation (tok/s, higher is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 111 |
| 2k | 109 |
| 8k | 106 |
| 16k | 105 |
| 30k | 104 |

### Prompt processing (tok/s, higher is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 1,528 |
| 2k | 2,626 |
| 8k | 3,239 |
| 16k | 3,258 |
| 30k | 3,081 |

### Time to first token (s, lower is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 0.323 |
| 2k | 0.778 |
| 8k | 2.47 |
| 16k | 4.90 |
| 30k | 9.80 |

### Time per output token (ms, lower is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 9.00 |
| 2k | 9.16 |
| 8k | 9.45 |
| 16k | 9.51 |
| 30k | 9.58 |

### Total time (s, lower is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 1.46 |
| 2k | 1.94 |
| 8k | 3.67 |
| 16k | 6.14 |
| 30k | 11.0 |

### Peak memory (GiB, lower is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 22.1 |
| 2k | 22.1 |
| 8k | 22.1 |
| 16k | 22.1 |
| 30k | 22.1 |

### Output bytes per second (B/s, higher is better)

| Context | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 0.5k | 557 |
| 2k | 545 |
| 8k | 535 |
| 16k | 523 |
| 30k | 493 |

## Concurrency

### Aggregate (tok/s)

| Streams | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 1 | 103 |
| 2 | 160 |
| 4 | 223 |

### Per stream (tok/s)

| Streams | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 1 | 108 |
| 2 | 85.1 |
| 4 | 61.6 |

### TTFT p50 (s)

| Streams | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 1 | 0.211 |
| 2 | 0.382 |
| 4 | 0.853 |

### TTFT p95 (s)

| Streams | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 1 | 0.229 |
| 2 | 0.428 |
| 4 | 0.919 |

### TPOT (ms)

| Streams | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 1 | 9.26 |
| 2 | 11.7 |
| 4 | 16.2 |

### Peak memory (GiB)

| Streams | ggml-org Q4_K_M 24 GiB (4x32k) |
|---|---|
| 1 | 22.1 |
| 2 | 22.1 |
| 4 | 22.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
