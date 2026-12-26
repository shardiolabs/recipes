# NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) | `nemochonk-nano-95b-a7b-mxfp4-vllm-96gib` | 2026-12-25 | keystone=0.6.0, engine=vllm-mistral5-nemochonk-0.1.dev1+g16916ca8d, gpu=RTX PRO 6000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 126 |
| 1k | 133 |
| 2k | 124 |
| 4k | 123 |
| 8k | 122 |
| 16k | 112 |
| 30k | 118 |
| 60k | 121 |

### Prompt processing (tok/s, higher is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 817 |
| 1k | 1,571 |
| 2k | 2,703 |
| 4k | 5,044 |
| 8k | 7,632 |
| 16k | 10,068 |
| 30k | 12,076 |
| 60k | 13,352 |

### Time to first token (s, lower is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 0.635 |
| 1k | 0.631 |
| 2k | 0.754 |
| 4k | 0.798 |
| 8k | 1.04 |
| 16k | 1.60 |
| 30k | 2.50 |
| 60k | 4.54 |

### Time per output token (ms, lower is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 7.96 |
| 1k | 7.54 |
| 2k | 8.04 |
| 4k | 8.16 |
| 8k | 8.16 |
| 16k | 8.95 |
| 30k | 8.50 |
| 60k | 8.24 |

### Total time (s, lower is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 1.63 |
| 1k | 1.57 |
| 2k | 1.75 |
| 4k | 1.83 |
| 8k | 2.07 |
| 16k | 2.73 |
| 30k | 3.56 |
| 60k | 5.62 |

### Peak memory (GiB, lower is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 73.3 |
| 1k | 73.3 |
| 2k | 73.3 |
| 4k | 73.3 |
| 8k | 73.3 |
| 16k | 73.7 |
| 30k | 74.2 |
| 60k | 74.2 |

### Output bytes per second (B/s, higher is better)

| Context | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 0.5k | 689 |
| 1k | 684 |
| 2k | 647 |
| 4k | 651 |
| 8k | 655 |
| 16k | 616 |
| 30k | 637 |
| 60k | 631 |

## Concurrency

### Aggregate (tok/s)

| Streams | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 1 | 98.8 |
| 2 | 162 |
| 3 | 234 |
| 4 | 267 |
| 5 | 310 |
| 6 | 347 |
| 7 | 376 |
| 8 | 410 |

### Per stream (tok/s)

| Streams | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 1 | 111 |
| 2 | 105 |
| 3 | 101 |
| 4 | 93.6 |
| 5 | 90.2 |
| 6 | 87.7 |
| 7 | 86.7 |
| 8 | 84.6 |

### TTFT p50 (s)

| Streams | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 1 | 0.563 |
| 2 | 1.02 |
| 3 | 1.45 |
| 4 | 1.90 |
| 5 | 2.21 |
| 6 | 2.84 |
| 7 | 3.21 |
| 8 | 3.66 |

### TTFT p95 (s)

| Streams | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 1 | 0.578 |
| 2 | 1.15 |
| 3 | 1.66 |
| 4 | 2.10 |
| 5 | 2.58 |
| 6 | 3.05 |
| 7 | 3.55 |
| 8 | 4.05 |

### TPOT (ms)

| Streams | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 1 | 9.04 |
| 2 | 9.51 |
| 3 | 9.94 |
| 4 | 10.7 |
| 5 | 11.1 |
| 6 | 11.4 |
| 7 | 11.5 |
| 8 | 11.8 |

### Peak memory (GiB)

| Streams | NemoChonk-Nano-95B-A7B MXFP4 vLLM (96 GiB) |
|---|---|
| 1 | 74.2 |
| 2 | 74.2 |
| 3 | 74.2 |
| 4 | 74.2 |
| 5 | 74.2 |
| 6 | 74.2 |
| 7 | 74.2 |
| 8 | 74.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
