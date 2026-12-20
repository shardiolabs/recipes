# llama.cpp MXFP4 (8 GiB) vs llama.cpp MXFP4 (12 GiB) vs llama.cpp MXFP4 (16 GiB) vs llama.cpp Q5_0 (24 GiB) vs llama.cpp Q5_0_XL (32 GiB)

Measured through Keystone with shardiolabs-bench 0.3.1. Each cell is the median of the runs at that point; percentages compare with llama.cpp MXFP4 (8 GiB).

| Series | Model | Measured | Meta |
|---|---|---|---|
| llama.cpp MXFP4 (8 GiB) | `cascade3-llamacpp-8gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-MXFP4 |
| llama.cpp MXFP4 (12 GiB) | `cascade3-llamacpp-12gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-MXFP4 |
| llama.cpp MXFP4 (16 GiB) | `cascade3-llamacpp-16gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-MXFP4 |
| llama.cpp Q5_0 (24 GiB) | `cascade3-llamacpp-24gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-Q5_0 |
| llama.cpp Q5_0_XL (32 GiB) | `cascade3-llamacpp-32gib` | 2026-12-20 | keystone=0.5.0, engine=llamacpp-1.2.0-dev-3b72f5d, gpu=RTX-PRO-6000-Blackwell-96GB, precision=FiskQ-Q5_0_XL |

## Context sweep

### Generation (tok/s, higher is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 152 | 197 (+30.0%) | 282 (+86.0%) | 308 (+102.7%) | 294 (+93.7%) |
| 2k | 148 | 195 (+31.8%) | 277 (+86.9%) | 306 (+106.3%) | 292 (+97.0%) |
| 8k | 146 | 192 (+31.7%) | 270 (+85.0%) | 297 (+104.0%) | 283 (+93.8%) |
| 16k | 140 | 189 (+34.9%) | 265 (+88.9%) | 285 (+103.6%) | 277 (+97.3%) |
| 30k | 135 | 179 (+32.2%) | 238 (+76.4%) | 268 (+98.3%) | 261 (+92.8%) |

### Prompt processing (tok/s, higher is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 1,301 | 1,877 (+44.3%) | 3,206 (+146.3%) | 7,456 (+472.9%) | 7,254 (+457.5%) |
| 2k | 1,610 | 2,313 (+43.7%) | 4,064 (+152.5%) | 11,093 (+589.1%) | 10,628 (+560.3%) |
| 8k | 1,375 | 2,520 (+83.3%) | 4,361 (+217.2%) | 13,287 (+866.4%) | 12,848 (+834.5%) |
| 16k | 1,781 | 2,632 (+47.8%) | 4,532 (+154.5%) | 13,586 (+662.8%) | 13,198 (+641.0%) |
| 30k | 1,781 | 2,655 (+49.0%) | 4,574 (+156.8%) | 13,486 (+657.0%) | 13,151 (+638.2%) |

### Time to first token (s, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 0.388 | 0.269 (-30.7%) | 0.152 (-60.8%) | 0.067 (-82.6%) | 0.070 (-82.1%) |
| 2k | 1.25 | 0.871 (-30.1%) | 0.496 (-60.2%) | 0.181 (-85.4%) | 0.189 (-84.8%) |
| 8k | 5.80 | 3.16 (-45.6%) | 1.84 (-68.2%) | 0.602 (-89.6%) | 0.625 (-89.2%) |
| 16k | 8.99 | 6.07 (-32.5%) | 3.52 (-60.8%) | 1.18 (-86.9%) | 1.21 (-86.5%) |
| 30k | 16.9 | 11.4 (-32.8%) | 6.59 (-61.1%) | 2.24 (-86.8%) | 2.30 (-86.4%) |

### Time per output token (ms, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 6.59 | 5.07 (-23.1%) | 3.54 (-46.2%) | 3.25 (-50.7%) | 3.40 (-48.4%) |
| 2k | 6.75 | 5.12 (-24.1%) | 3.61 (-46.5%) | 3.27 (-51.5%) | 3.43 (-49.2%) |
| 8k | 6.86 | 5.21 (-24.0%) | 3.71 (-45.9%) | 3.36 (-51.0%) | 3.54 (-48.4%) |
| 16k | 7.13 | 5.29 (-25.9%) | 3.78 (-47.1%) | 3.50 (-50.9%) | 3.62 (-49.3%) |
| 30k | 7.40 | 5.60 (-24.3%) | 4.19 (-43.3%) | 3.73 (-49.6%) | 3.84 (-48.1%) |

### Total time (s, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 1.23 | 0.913 (-25.8%) | 0.611 (-50.4%) | 0.481 (-60.9%) | 0.502 (-59.3%) |
| 2k | 2.12 | 1.52 (-28.2%) | 0.953 (-55.1%) | 0.598 (-71.8%) | 0.626 (-70.5%) |
| 8k | 6.65 | 3.80 (-42.8%) | 2.32 (-65.1%) | 1.03 (-84.5%) | 1.08 (-83.8%) |
| 16k | 9.97 | 6.74 (-32.4%) | 4.00 (-59.9%) | 1.62 (-83.7%) | 1.67 (-83.2%) |
| 30k | 17.9 | 12.1 (-32.6%) | 7.11 (-60.3%) | 2.71 (-84.9%) | 2.78 (-84.5%) |

### Peak memory (GiB, lower is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 6.10 | 10.5 (+72.6%) | 14.3 (+134.7%) | 23.1 (+278.9%) | 25.5 (+318.3%) |
| 2k | 6.10 | 10.5 (+72.6%) | 14.3 (+134.7%) | 23.1 (+278.9%) | 25.5 (+318.3%) |
| 8k | 6.10 | 10.5 (+72.6%) | 14.3 (+134.7%) | 23.1 (+278.9%) | 25.5 (+318.3%) |
| 16k | 6.10 | 10.5 (+72.6%) | 14.3 (+134.7%) | 23.1 (+278.9%) | 25.5 (+318.3%) |
| 30k | 6.10 | 10.5 (+72.6%) | 14.3 (+134.7%) | 23.1 (+278.9%) | 25.5 (+318.3%) |

### Output bytes per second (B/s, higher is better)

| Context | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 0.5k | 721 | 949 (+31.7%) | 1,352 (+87.6%) | 1,410 (+95.6%) | 1,450 (+101.1%) |
| 2k | 715 | 921 (+28.8%) | 1,142 (+59.7%) | 1,405 (+96.4%) | 1,417 (+98.1%) |
| 8k | 581 | 787 (+35.5%) | 1,054 (+81.4%) | 1,254 (+115.7%) | 1,350 (+132.3%) |
| 16k | 686 | 938 (+36.8%) | 1,412 (+106.0%) | 1,350 (+96.9%) | 1,396 (+103.6%) |
| 30k | 640 | 875 (+36.6%) | 1,129 (+76.2%) | 1,220 (+90.5%) | 1,210 (+89.0%) |

## Concurrency

### Aggregate (tok/s)

| Streams | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 1 | 129 | 180 (+39.6%) | 258 (+99.8%) | 302 (+133.5%) | 293 (+126.7%) |
| 2 | – | – | – | 454 | 438 |
| 4 | – | – | – | 618 | 586 |

### Per stream (tok/s)

| Streams | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 1 | 142 | 193 (+35.8%) | 275 (+93.4%) | 310 (+117.8%) | 300 (+111.3%) |
| 2 | – | – | – | 236 | 226 |
| 4 | – | – | – | 161 | 154 |

### TTFT p50 (s)

| Streams | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 1 | 0.365 | 0.197 (-46.0%) | 0.123 (-66.2%) | 0.045 (-87.6%) | 0.046 (-87.4%) |
| 2 | – | – | – | 0.076 | 0.077 |
| 4 | – | – | – | 0.142 | 0.169 |

### TTFT p95 (s)

| Streams | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 1 | 0.367 | 0.262 (-28.5%) | 0.138 (-62.3%) | 0.046 (-87.4%) | 0.046 (-87.4%) |
| 2 | – | – | – | 0.091 | 0.082 |
| 4 | – | – | – | 0.171 | 0.176 |

### TPOT (ms)

| Streams | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 1 | 7.04 | 5.18 (-26.3%) | 3.64 (-48.3%) | 3.23 (-54.1%) | 3.33 (-52.7%) |
| 2 | – | – | – | 4.24 | 4.43 |
| 4 | – | – | – | 6.20 | 6.50 |

### Peak memory (GiB)

| Streams | llama.cpp MXFP4 (8 GiB) | llama.cpp MXFP4 (12 GiB) | llama.cpp MXFP4 (16 GiB) | llama.cpp Q5_0 (24 GiB) | llama.cpp Q5_0_XL (32 GiB) |
|---|---|---|---|---|---|
| 1 | 6.10 | 10.5 (+72.6%) | 14.3 (+134.7%) | 23.1 (+278.9%) | 25.5 (+318.3%) |
| 2 | – | – | – | 23.1 | 25.5 |
| 4 | – | – | – | 23.1 | 25.5 |

Produced by `shardiolabs-bench report`; settings and per-run spread are in report.html.
