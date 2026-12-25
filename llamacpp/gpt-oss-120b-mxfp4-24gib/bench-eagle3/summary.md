# GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k)

Measured through Keystone with shardiolabs-bench 0.3.2. Each cell is the median of the runs at that point; percentages compare with GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k).

| Series | Model | Measured | Meta |
|---|---|---|---|
| GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) | `gpt-oss-120b-mxfp4-24gib-eagle3` | 2026-12-24 | keystone=0.6.0, engine=llamacpp-d5805a3, gpu=NVIDIA RTX PRO 4000 Blackwell |

## Context sweep

### Generation (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 25.9 |
| 2k | 25.3 |
| 8k | 26.2 |
| 16k | 24.7 |
| 30k | 26.4 |

### Prompt processing (tok/s, higher is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 178 |
| 2k | 219 |
| 8k | 235 |
| 16k | 237 |
| 30k | 248 |

### Time to first token (s, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 2.83 |
| 2k | 9.39 |
| 8k | 34.7 |
| 16k | 68.1 |
| 30k | 122 |

### Time per output token (ms, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 38.6 |
| 2k | 39.5 |
| 8k | 38.1 |
| 16k | 40.4 |
| 30k | 37.9 |

### Total time (s, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 7.69 |
| 2k | 14.4 |
| 8k | 39.7 |
| 16k | 72.7 |
| 30k | 126 |

### Peak memory (GiB, lower is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 19.2 |
| 2k | 19.2 |
| 8k | 19.2 |
| 16k | 19.2 |
| 30k | 19.2 |

### Output bytes per second (B/s, higher is better)

| Context | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 0.5k | 126 |
| 2k | 126 |
| 8k | 128 |
| 16k | 125 |
| 30k | 129 |

## Concurrency

### Aggregate (tok/s)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 16.9 |

### Per stream (tok/s)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 18.3 |

### TTFT p50 (s)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 2.19 |

### TTFT p95 (s)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 2.31 |

### TPOT (ms)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 54.7 |

### Draft acceptance (%)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 47.0% |

### Tok/verify (τ) (tok/step)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 2.40 |

### Peak memory (GiB)

| Streams | GPT-OSS-120B MXFP4 24GiB + EAGLE-3 (1x32k) |
|---|---|
| 1 | 19.2 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
