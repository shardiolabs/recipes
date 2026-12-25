# GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k | `glm-53-flash-maya-s24-48gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA A100-SXM4-80GB |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 19.3 |
| 2k | 20.2 |
| 8k | 21.6 |
| 16k | 19.6 |
| 30k | 22.2 |
| 60k | 22.0 |

### Prompt processing (tok/s, higher is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 125 |
| 2k | 149 |
| 8k | 166 |
| 16k | 165 |
| 30k | 164 |
| 60k | 165 |

### Time to first token (s, lower is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 4.10 |
| 2k | 13.7 |
| 8k | 48.1 |
| 16k | 97.4 |
| 30k | 185 |
| 60k | 367 |

### Time per output token (ms, lower is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 51.7 |
| 2k | 49.4 |
| 8k | 46.4 |
| 16k | 51.1 |
| 30k | 45.0 |
| 60k | 45.4 |

### Total time (s, lower is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 10.6 |
| 2k | 20.1 |
| 8k | 55.1 |
| 16k | 103 |
| 30k | 191 |
| 60k | 373 |

### Peak memory (GiB, lower is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 42.1 |
| 2k | 42.1 |
| 8k | 42.1 |
| 16k | 42.1 |
| 30k | 42.1 |
| 60k | 42.5 |

### Output bytes per second (B/s, higher is better)

| Context | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 0.5k | 94.3 |
| 2k | 99.2 |
| 8k | 91.8 |
| 16k | 91.7 |
| 30k | 91.9 |
| 60k | 88.5 |

## Concurrency

### Aggregate (tok/s)

| Streams | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 1 | 17.0 |
| 2 | 15.9 |

### Per stream (tok/s)

| Streams | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 1 | 18.5 |
| 2 | 8.43 |

### TTFT p50 (s)

| Streams | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 1 | 2.41 |
| 2 | 4.48 |

### TTFT p95 (s)

| Streams | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 1 | 2.47 |
| 2 | 4.90 |

### TPOT (ms)

| Streams | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 1 | 54.2 |
| 2 | 119 |

### Peak memory (GiB)

| Streams | GLM-5.3-Flash Maya-S24 48GiB MoE-cache 64k |
|---|---|
| 1 | 42.1 |
| 2 | 42.1 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
