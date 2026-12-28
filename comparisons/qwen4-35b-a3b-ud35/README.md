# Qwen4-35B-A3B: Unsloth Dynamic 3.5 (`b068eecc`) vs. GSQ-RCO, dondon, ggml-org, and UD3.1 across 8–32 GiB

End-to-end evaluation of **Unsloth Dynamic 3.5** (`unsloth/Qwen4-35B-A3B-GGUF` at `b068eeccbecff93347583944ec4d42bca763b8ce`, released `2026-12-28`) across six quants (`UD-IQ1_S`, `UD-IQ2_XS`, `UD-Q2_K_XL`, `UD-IQ3_S`, `UD-Q3_K_XL`, and `UD-Q4_K_XL`), measured through published **Keystone `0.6.0`** on stock `llama.cpp` `1.2.0-dev` (`e251ff1`) against every prior Qwen4-35B-A3B tier champion in this repository.

## Key findings

1. **`UD3.5 UD-IQ3_S` sets a new accuracy record (`119/140 = 85.0%` MMLU-Pro-140) with the lowest token usage among the six UD3.5 quants (`1,053.4` mean tok)** — `+2.9 pts` above `ggml-org Q4_K_M` (`115/140`) and `+4.3 pts` above `GSQ-RCO IQ3_XXS` (`113/140`), while shrinking the 24 GiB GPU backbone to `17.10 GiB`. That cuts projected discrete VRAM by **`~3.6 GiB`** versus `ggml-org Q4_K_M 4×32k` (`~18.5 GiB` vs. `22.14 GiB`, leaving `3+ GiB` headroom inside a strict 24 GB card's `~21.75–22.0 GiB` managed limit), reaches **`218 tok/s` C8 on GB10** (`+13.5%` vs. old `UD-IQ4_XS` `192 tok/s`), and enables **`1×32k` 24 GiB Vision** (`2×` the context of old `UD-IQ4_XS` `1×16k`).
2. **`UD3.5 UD-Q2_K_XL` is the first Qwen4-35B-A3B checkpoint to score `30/30 (100.0%)` on `Tools-30`** while matching `ggml-org Q4_K_M` on both **`MMLU-Pro-140` (`115/140 = 82.1%`, `12` trunc)** and **`GSM8K-250` (`244/250 = 97.6%`, `0` trunc)**. On 12 GiB (`--moe-cache-mib 7808`), it beats `GSQ-RCO IQ3_XXS 12 GiB` on every quality metric (`+1.4 pts` MMLU-Pro, `+1` GSM8K, `30/30` Tools), speed (`84.4` vs. `83.1` C1 agg), and RAM (`20 GiB` vs. `26 GiB`).
3. **`UD3.5 UD-IQ2_XS` (`12.11 GiB` GPU + `10.73 GiB` PLE) transforms 8, 12, and 16 GiB**:
   - **16 GiB all-GPU:** fits **`4×32k`** in `14.1 GiB` (`104 C1 / 172 C2 / 252 C4`, `4,317 tok/s` prefill @ 16k, `14 GiB` RAM), **`8×16k`** in `14.2 GiB` (`314 tok/s` C8, beating old `UD-IQ2_S` `297` C8 by `+17 tok/s`, `-0.96 GiB` VRAM, and `+5` GSM8K), and **`1×32k + MTP n=2`** in `13.0 GiB` (`134–129 tok/s`, $\tau = 2.21$).
   - **8 & 12 GiB MoE-cache:** scores **`112/140 (80.0%)` MMLU-Pro-140** and **`244/250 (97.6%)` GSM8K** — **`+5.0 pts`** above `dondon Q2_K_S` (`75.0%`) at the same `20 GiB` RAM reservation on 8 GiB (`18` vs. `16 GiB` on 12 GiB), and beats `GSQ-RCO IQ3_XXS` on speed (`75.1` vs. `72.4` C1 on 8 GiB; `88.7` vs. `83.1` C1 and `+38%` prefill on 12 GiB) with `8 GiB` less host RAM.
4. **Why `UD3.5 UD-IQ1_S` was NOT promoted:** Unlike the 2-bit and 3-bit UD3.5 quants, `UD3.5 UD-IQ1_S` measured `99/140 (70.7%)` MMLU-Pro-140 (`25` truncated, `1,490.7` mean tokens) and `239/250 (95.6%)` GSM8K (`4` truncated, `390.9` mean tokens) — no improvement over the Dec 7 `UD-IQ1_S` checkpoint.

## Accuracy & token efficiency (pinned `eval_accuracy.py`, `temperature: 0`, `max_tokens: 4096`)

| Checkpoint | Weights + PLE | MMLU-Pro-140 | Non-trunc | Trunc | Mean tok | GSM8K-250 | Tools-30 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`UD3.5 UD-IQ3_S`** | `17.10 + 10.73` (`27.83 GiB`) | **`119/140 (85.0%)`** | **`90.8%`** | **`9`** | **`1,053.4`** | `241/250 (96.4%)` | `29/30 (96.7%)` | **Promoted: 24 GiB (`4×32k`, `8×16k`, Vision)** |
| **`UD3.5 UD-Q2_K_XL`** | `15.05 + 10.73` (`25.78 GiB`) | **`115/140 (82.1%)`** | `89.8%` | `12` | `1,128.7` | **`244/250 (97.6%)`** | **`30/30 (100.0%)`** | **Promoted: 12 GiB peak-quality (`1×32k`)** |
| `UD3.5 UD-Q3_K_XL` | `18.03 + 10.73` (`28.76 GiB`) | `115/140 (82.1%)` | `90.6%` | `13` | `1,098.6` | `242/250 (96.8%)` | `29/30 (96.7%)` | Outperformed by `UD-IQ3_S` on 24 GiB (`+7.5%` speed, `-0.93 GiB`, `+2.9 pts` MMLU-Pro) |
| **`UD3.5 UD-Q4_K_XL`** | `23.37 + 10.73` (`34.10 GiB`) | `114/140 (81.4%)` | `88.4%` | `11` | `1,072.7` | `243/250 (97.2%)` | `29/30 (96.7%)` | **Promoted: 32 GiB Vision (`1×131k`)** |
| **`UD3.5 UD-IQ2_XS`** | `12.11 + 10.73` (`22.84 GiB`) | `112/140 (80.0%)` | `89.6%` | `15` | `1,218.7` | **`244/250 (97.6%)`** | `29/30 (96.7%)` | **Promoted: 8 GiB, 12 GiB fast/low-RAM, 16 GiB all-GPU** |
| `UD3.5 UD-IQ1_S` | `9.66 + 10.73` (`20.39 GiB`) | `99/140 (70.7%)` | `86.1%` | `25` | `1,490.7` | `239/250 (95.6%)` | `29/30 (96.7%)` | Not promoted (matches old `UD-IQ1_S`) |
| *Prev 24G:* `ggml Q4_K_M` | `30.64 GiB` (3 shards) | `115/140 (82.1%)` | `90.6%` | `13` | `1,132.1` | `244/250 (97.6%)` | `29/30 (96.7%)` | Strong RTX 3090 reference (`22.14 GiB`); `UD-IQ3_S` gives `~3.6 GiB` lower projected VRAM + `+2.9 pts` MMLU-Pro |
| *Prev 8/12G:* `GSQ IQ3_XXS` | `14.47 + 20.27` (`34.74 GiB`) | `113/140 (80.7%)` | `87.6%` | `11` | `1,047.0` | `243/250 (97.2%)` | `29/30 (96.7%)` | Superseded by `UD-Q2_K_XL` (12 GiB) and `UD-IQ2_XS` (8/12/16 GiB) |
| *Prev low-RAM:* `dondon Q2_K_S` | `13.0 + 10.7` (`23.70 GiB`) | `105/140 (75.0%)` | — | — | — | `243/250 (97.2%)` | `29/30 (96.7%)` | Superseded by `UD-IQ2_XS` (`+5.0 pts` MMLU-Pro; same `20 GiB` RAM on 8 GiB, `18` vs. `16 GiB` on 12 GiB) |
| *Prev 16G:* old `UD-IQ2_S` | `13.06 + 10.73` (`23.79 GiB`) | — | — | — | — | `239/250 (95.6%)` | `29/30 (96.7%)` | Superseded by `UD-IQ2_XS` (`4×32k` & `8×16k`, `+5` GSM8K, `-0.96 GiB`) |

## Throughput across 8, 12, and 16 GiB (RTX 4090 Laptop 16 GB, Keystone `0.6.0`)

| Tier & Quant | Config | Peak VRAM | RAM | Decode `0.5k–30k` (tok/s) | Prefill @ 16k | C1 agg (tok/s) | Max C agg (tok/s) |
|---|---|---:|---:|---|---:|---:|---:|
| **8 GiB `UD-IQ2_XS`** | `1×32k`, `--moe-cache-mib 4096` | **6.92 GiB** | 20 GiB | **90.5 / 78.2 / 86.3 / 81.3 / 77.6** | **1,423** | **75.1** | — |
| 8 GiB `UD-Q2_K_XL` | `1×32k`, `--moe-cache-mib 3968` | 6.93 GiB | 22 GiB | 64.1 / 60.5 / 59.2 / 60.8 / 60.7 | 654 | 52.7 | — |
| **12 GiB `UD-IQ2_XS`** | `1×32k`, `--moe-cache-mib 7808` | **10.55 GiB** | **18 GiB** | **91.7 / 89.8 / 86.7 / 81.2 / 80.8** | **2,245** | **88.7** | — |
| **12 GiB `UD-Q2_K_XL`** | `1×32k`, `--moe-cache-mib 7808` | 10.68 GiB | 20 GiB | **92.0 / 89.7 / 86.6 / 91.4 / 87.3** | 1,644 | **84.4** | — |
| 12 GiB `UD-IQ3_S` | `1×32k`, `--moe-cache-mib 7680` | 10.5 GiB | 22 GiB | 68.4 / 71.4 / 72.9 / 73.9 / 76.3 | 801 | 61.1 | — |
| **16 GiB `UD-IQ2_XS`** | **`4×32k` all-GPU** | **14.1 GiB** | **14 GiB** | **107 / 105 / 98.1 / 100 / 98.2** | **4,317** | **104** | **252 (C4)** |
| **16 GiB `UD-IQ2_XS`** | **`8×16k` all-GPU** | **14.2 GiB** | **14 GiB** | 103 / 98.5 / 93.9 / 97.8 (`0.5k–16k`) | 4,315 | 97.5 | **314 (C8)** |
| **16 GiB `UD-IQ2_XS`** | **`1×32k` + MTP `n=2`** | **13.0 GiB** | **14 GiB** | **134 / 130 / 137 / 122 / 129** | 3,578 | **117** ($\tau=2.21$) | — |
| 16 GiB `UD-Q2_K_XL` | `4×32k`, `--moe-cache-mib 10240` | 14.7 GiB | 18 GiB | 93.1 / 94.9 / 89.7 / 86.3 / 88.0 | 2,368 | 87.0 | 194 (C4) |

![8-16 GiB UD3.5 decode speed](bench/8-16gib/charts/context-decode_tps.png)

![8-16 GiB UD3.5 concurrency aggregate throughput](bench/8-16gib/charts/concurrency-aggregate_tps.png)

Full 8–16 GiB report: [bench/8-16gib/summary.md](bench/8-16gib/summary.md) · [bench/8-16gib/report.html](bench/8-16gib/report.html).

## Throughput on 24 GiB (`UD-IQ3_S` vs. `UD-Q3_K_XL`, GB10, Keystone `0.6.0`)

| Quant & Layout | Decode `0.5k–30k` (GB10, tok/s) | C1 / C2 / C4 / C8 agg (tok/s) | Total unified (GB10) | Projected discrete VRAM |
|---|---|---:|---:|---:|
| **`UD-IQ3_S 4×32k`** | **64.9 / 63.8 / 60.6 / 60.1 / 59.4** | **62.8 / 107 / 159 / —** | **24.8 GiB** | **~18.5 GiB** |
| **`UD-IQ3_S 8×16k`** | **65.2 / 63.6 / 60.2 / 61.2** | **64.3 / 108 / 158 / 218** | **25.8 GiB** | **~18.8 GiB** |
| `UD-Q3_K_XL 4×32k` | 59.3 / 57.3 / 54.4 / 56.9 / 56.0 | 57.8 / 99.7 / 148 / — | 25.7 GiB | ~19.4 GiB |
| `UD-Q3_K_XL 8×16k` | 59.7 / 57.7 / 55.1 / 55.3 | 59.3 / 96.3 / 148 / 205 | 26.8 GiB | ~19.7 GiB |

![24 GiB UD3.5 decode speed on GB10](bench/24gib/charts/context-decode_tps.png)

![24 GiB UD3.5 concurrency on GB10](bench/24gib/charts/concurrency-aggregate_tps.png)

Full 24 GiB report: [bench/24gib/summary.md](bench/24gib/summary.md) · [bench/24gib/report.html](bench/24gib/report.html). Raw extra accuracy artifacts: [UD-IQ1_S](bench/accuracy/ud-iq1s/) · [UD-Q3_K_XL](bench/accuracy/ud-q3kxl/).
