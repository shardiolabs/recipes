# GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k | `glm-53-flash-maya-xs-80gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA A100-SXM4-80GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 59.8 |
| 2k | 58.6 |
| 8k | 58.0 |
| 16k | 57.9 |
| 30k | 56.6 |
| 60k | 54.6 |

### Prompt processing (tok/s, higher is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 630 |
| 2k | 716 |
| 8k | 787 |
| 16k | 747 |
| 30k | 679 |
| 60k | 684 |

### Time to first token (s, lower is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 0.810 |
| 2k | 2.85 |
| 8k | 10.3 |
| 16k | 21.4 |
| 30k | 44.5 |
| 60k | 88.7 |

### Time per output token (ms, lower is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 16.7 |
| 2k | 17.1 |
| 8k | 17.2 |
| 16k | 17.3 |
| 30k | 17.7 |
| 60k | 18.3 |

### Total time (s, lower is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 2.94 |
| 2k | 5.02 |
| 8k | 12.5 |
| 16k | 23.7 |
| 30k | 46.7 |
| 60k | 91.0 |

### Peak memory (GiB, lower is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 70.9 |
| 2k | 70.9 |
| 8k | 70.9 |
| 16k | 70.9 |
| 30k | 70.9 |
| 60k | 70.9 |

### Output bytes per second (B/s, higher is better)

| Context | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 0.5k | 263 |
| 2k | 269 |
| 8k | 274 |
| 16k | 253 |
| 30k | 258 |
| 60k | 245 |

## Concurrency

### Aggregate (tok/s)

| Streams | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 1 | 57.3 |
| 2 | 88.9 |
| 4 | 125 |

### Per stream (tok/s)

| Streams | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 1 | 59.3 |
| 2 | 47.1 |
| 4 | 33.3 |

### TTFT p50 (s)

| Streams | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 1 | 0.322 |
| 2 | 0.655 |
| 4 | 1.12 |

### TTFT p95 (s)

| Streams | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 1 | 0.342 |
| 2 | 0.900 |
| 4 | 1.15 |

### TPOT (ms)

| Streams | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 1 | 16.9 |
| 2 | 21.2 |
| 4 | 30.0 |

### Peak memory (GiB)

| Streams | GLM-5.3-Flash Maya-XS 80GiB All-GPU 64k |
|---|---|
| 1 | 70.9 |
| 2 | 70.9 |
| 4 | 70.9 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
