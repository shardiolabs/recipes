# Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k.

| Series | Model | Measured | Meta |
|---|---|---|---|
| Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k | `nemotron-35-super-vl-iq2m-16gib` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA GeForce RTX 5060 Ti |

## Context sweep

### Generation (tok/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 8.33 |
| 2k | 8.18 |
| 8k | 7.16 |
| 16k | 9.50 |
| 30k | 8.15 |
| 60k | 7.91 |

### Prompt processing (tok/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 95.2 |
| 2k | 115 |
| 8k | 103 |
| 16k | 111 |
| 30k | 130 |
| 60k | 110 |

### Time to first token (s, lower is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 5.21 |
| 2k | 17.4 |
| 8k | 77.3 |
| 16k | 143 |
| 30k | 233 |
| 60k | 550 |

### Time per output token (ms, lower is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 120 |
| 2k | 122 |
| 8k | 140 |
| 16k | 105 |
| 30k | 123 |
| 60k | 126 |

### Total time (s, lower is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 20.4 |
| 2k | 33.4 |
| 8k | 103 |
| 16k | 157 |
| 30k | 245 |
| 60k | 571 |

### Peak memory (GiB, lower is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 14.0 |
| 2k | 14.0 |
| 8k | 14.0 |
| 16k | 14.0 |
| 30k | 14.0 |
| 60k | 14.0 |

### Output bytes per second (B/s, higher is better)

| Context | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 0.5k | 40.4 |
| 2k | 39.8 |
| 8k | 30.9 |
| 16k | 37.3 |
| 30k | 39.4 |
| 60k | 37.3 |

## Concurrency

### Aggregate (tok/s)

| Streams | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 1 | 7.42 |

### Per stream (tok/s)

| Streams | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 1 | 7.85 |

### TTFT p50 (s)

| Streams | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 1 | 4.11 |

### TTFT p95 (s)

| Streams | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 1 | 4.98 |

### TPOT (ms)

| Streams | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 1 | 127 |

### Peak memory (GiB)

| Streams | Nemotron-3.5-Super-VL IQ2_M 16GiB MoE-cache 64k |
|---|---|
| 1 | 14.0 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
