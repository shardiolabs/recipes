# GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k | `glm-53-flash-maya-xs-24gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA RTX PRO 4000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 13.9 |
| 2k | 14.4 |
| 8k | 13.8 |
| 16k | 14.7 |
| 30k | 15.9 |
| 60k | 15.2 |

### Prompt processing (tok/s, higher is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 102 |
| 2k | 128 |
| 8k | 143 |
| 16k | 122 |
| 30k | 145 |
| 60k | 150 |

### Time to first token (s, lower is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 5.03 |
| 2k | 16.0 |
| 8k | 56.7 |
| 16k | 132 |
| 30k | 208 |
| 60k | 404 |

### Time per output token (ms, lower is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 71.8 |
| 2k | 69.5 |
| 8k | 72.2 |
| 16k | 68.1 |
| 30k | 62.9 |
| 60k | 65.9 |

### Total time (s, lower is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 14.2 |
| 2k | 24.8 |
| 8k | 65.9 |
| 16k | 139 |
| 30k | 216 |
| 60k | 413 |

### Peak memory (GiB, lower is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 22.4 |
| 2k | 22.4 |
| 8k | 22.4 |
| 16k | 22.4 |
| 30k | 22.4 |
| 60k | 22.4 |

### Output bytes per second (B/s, higher is better)

| Context | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 63.8 |
| 2k | 68.5 |
| 8k | 65.6 |
| 16k | 66.0 |
| 30k | 66.8 |
| 60k | 62.3 |

## Concurrency

### Aggregate (tok/s)

| Streams | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 1 | 13.7 |
| 2 | 10.9 |

### Per stream (tok/s)

| Streams | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 1 | 14.7 |
| 2 | 5.84 |

### TTFT p50 (s)

| Streams | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 1 | 2.70 |
| 2 | 5.37 |

### TTFT p95 (s)

| Streams | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 1 | 2.72 |
| 2 | 6.67 |

### TPOT (ms)

| Streams | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 1 | 67.8 |
| 2 | 171 |

### Peak memory (GiB)

| Streams | GLM-5.3-Flash Maya-XS 24GiB MoE-cache 64k |
|---|---|
| 1 | 22.4 |
| 2 | 22.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
