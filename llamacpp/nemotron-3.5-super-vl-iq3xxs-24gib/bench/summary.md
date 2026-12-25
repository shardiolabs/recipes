# Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k | `nemotron-35-super-vl-iq3xxs-24gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA RTX PRO 4000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 12.2 |
| 2k | 12.3 |
| 8k | 12.0 |
| 16k | 10.2 |
| 30k | 9.62 |
| 60k | 12.1 |

### Prompt processing (tok/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 118 |
| 2k | 142 |
| 8k | 154 |
| 16k | 123 |
| 30k | 135 |
| 60k | 165 |

### Time to first token (s, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 4.22 |
| 2k | 14.4 |
| 8k | 51.7 |
| 16k | 129 |
| 30k | 223 |
| 60k | 365 |

### Time per output token (ms, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 81.7 |
| 2k | 81.3 |
| 8k | 83.7 |
| 16k | 98.1 |
| 30k | 104 |
| 60k | 82.3 |

### Total time (s, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 14.6 |
| 2k | 24.7 |
| 8k | 62.4 |
| 16k | 142 |
| 30k | 236 |
| 60k | 376 |

### Peak memory (GiB, lower is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 18.4 |
| 2k | 18.4 |
| 8k | 18.4 |
| 16k | 18.4 |
| 30k | 18.4 |
| 60k | 18.4 |

### Output bytes per second (B/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 0.5k | 60.3 |
| 2k | 62.7 |
| 8k | 58.8 |
| 16k | 48.6 |
| 30k | 47.0 |
| 60k | 61.0 |

## Concurrency

### Aggregate (tok/s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 1 | 12.0 |

### Per stream (tok/s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 1 | 12.8 |

### TTFT p50 (s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 1 | 2.98 |

### TTFT p95 (s)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 1 | 3.05 |

### TPOT (ms)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 1 | 78.1 |

### Peak memory (GiB)

| Streams | Nemotron-3.5-Super-VL IQ3_XXS 24GiB MoE-cache 64k |
|---|---|
| 1 | 18.4 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
