# SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8).

| Series | Model | Measured | Meta |
|---|---|---|---|
| SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) | `muse-glimmer-15-30b-sglang-32gib` | 2026-12-19 | keystone=0.5.0-direct, engine=sglang-pr59492, gpu=RTX-5090-32GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 175 |
| 2k | 177 |
| 8k | 148 |
| 16k | 134 |
| 30k | 148 |
| 60k | 127 |

### Prompt processing (tok/s, higher is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 3,955 |
| 2k | 4,141 |
| 8k | 4,051 |
| 16k | 3,974 |
| 30k | 3,854 |
| 60k | 3,618 |

### Time to first token (s, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 0.126 |
| 2k | 0.493 |
| 8k | 1.97 |
| 16k | 4.03 |
| 30k | 7.85 |
| 60k | 16.7 |

### Time per output token (ms, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 5.73 |
| 2k | 5.65 |
| 8k | 6.78 |
| 16k | 7.48 |
| 30k | 6.77 |
| 60k | 7.86 |

### Total time (s, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 0.854 |
| 2k | 1.22 |
| 8k | 2.83 |
| 16k | 4.98 |
| 30k | 8.71 |
| 60k | 17.7 |

### Peak memory (GiB, lower is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 30.5 |
| 2k | 30.5 |
| 8k | 30.5 |
| 16k | 30.5 |
| 30k | 30.5 |
| 60k | 30.5 |

### Output bytes per second (B/s, higher is better)

| Context | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 0.5k | 890 |
| 2k | 887 |
| 8k | 719 |
| 16k | 722 |
| 30k | 746 |
| 60k | 679 |

## Concurrency

### Aggregate (tok/s)

| Streams | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 1 | 187 |
| 2 | 301 |
| 4 | 399 |
| 8 | 467 |

### Per stream (tok/s)

| Streams | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 1 | 190 |
| 2 | 163 |
| 4 | 113 |
| 8 | 68.9 |

### TTFT p50 (s)

| Streams | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 1 | 0.056 |
| 2 | 0.053 |
| 4 | 0.074 |
| 8 | 0.108 |

### TTFT p95 (s)

| Streams | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 1 | 0.056 |
| 2 | 0.082 |
| 4 | 0.076 |
| 8 | 0.109 |

### TPOT (ms)

| Streams | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 1 | 5.25 |
| 2 | 6.15 |
| 4 | 8.82 |
| 8 | 14.5 |

### Peak memory (GiB)

| Streams | SGLang NVFP4 + DFlash-2 (32 GiB, BF16 KV, MM, C8) |
|---|---|
| 1 | 30.5 |
| 2 | 30.5 |
| 4 | 30.5 |
| 8 | 30.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
