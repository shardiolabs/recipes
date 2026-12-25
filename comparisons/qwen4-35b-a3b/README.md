# Qwen4-35B-A3B: measured recipes from 8 GiB to 100 GiB

Twenty-one verified [Keystone](https://github.com/shardiolabs/keystone) recipes (17 text/concurrent recipes plus 4 multimodal vision recipes) covering every GPU memory tier from **8 GiB to 100 GiB** across `llama.cpp`, `vLLM`, and `SGLang`, plus four deep-dive comparisons ([Betelgeuse v0.10.1 vs. stock llama.cpp](../qwen4-35b-a3b-betelgeuse-vs-llamacpp/) · [Atomic Engine r5 vs. llama.cpp (+MTP)](../qwen4-35b-a3b-atomic-vs-llamacpp/) · [llama.cpp 8–16 GiB](../qwen4-35b-a3b-llamacpp/) · [SGLang NVFP4 + DFlash2](../qwen4-35b-a3b-sglang/)).

Because Qwen4-35B-A3B's per-layer embedding (PLE) table (`10.73 GiB` Unsloth / `20.27 GiB` GSQ Q8_0 / `19.1 GiB` FP8) stays in host RAM or streams on demand via `--lazy-mode on`, **every VRAM tier from 8 GiB upward sustains concurrent serving**, while stock `llama.cpp`'s dynamic `--moe-cache-mib` LRU cache lifts 8 GiB single-stream decode above `100 tok/s`.

![Qwen4-35B-A3B measured recipes from 8 GiB to 100 GiB](../qwen4-35b-a3b-llamacpp/bench/summary/all-tiers-wide-dark.png)

*Charts: [all-tiers initial 7-recipe snapshot (dark)](../qwen4-35b-a3b-llamacpp/bench/summary/all-tiers-wide-dark.png) / [(light)](../qwen4-35b-a3b-llamacpp/bench/summary/all-tiers-wide.png) · [Atomic r5 vs. llama.cpp +MTP (dark)](../qwen4-35b-a3b-atomic-vs-llamacpp/bench/summary/summary-wide-dark.png) / [(light)](../qwen4-35b-a3b-atomic-vs-llamacpp/bench/summary/summary-wide.png) · [16 GiB GSQ-RCO (dark)](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/bench/summary/summary-wide-dark.png) / [(light)](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/bench/summary/summary-wide.png) · [SGLang NVFP4 (dark)](../qwen4-35b-a3b-sglang/bench/summary/summary-wide-dark.png) / [(light)](../qwen4-35b-a3b-sglang/bench/summary/summary-wide.png).*

## All recipes at a glance

| VRAM tier | Recipe | Engine & quant | Slots / KV | C1 (tok/s) | **Max concurrency (tok/s)** | GPU VRAM | GSM8K (250) | Tools (30) | Test hardware |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **8 GiB (GSQ quality)** | [llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib](../../llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib/) | llama.cpp `GSQ-RCO IQ3_XXS`, `--moe-cache-mib 4224` | 1×32k / Q8 | **86.3–81.8** (`72.4` C1 agg / `77.2` stream) | — | **6.96 GiB** | **243/250** (97.2%; `80.7%` MMLU-Pro)§ | 29/30§ | RTX 4090 Laptop (7.28 GiB cap) |
| **8 GiB (dondon 20G RAM)** | [llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib](../../llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib/) | llama.cpp `dondon Q2_K_S`, `--moe-cache-mib 4096` | 1×32k / Q8 | **93.8–91.9** (`81.2` C1 agg / `86.3` stream) | — | **6.90 GiB** | **243/250** (97.2%; `75.0%` MMLU-Pro)§ | 29/30§ | RTX 4090 Laptop (7.28 GiB cap) |
| **8 GiB (UD-IQ1_S C1)** | [llamacpp/qwen4-35b-a3b-iq1s-8gib](../../llamacpp/qwen4-35b-a3b-iq1s-8gib/) | llama.cpp `UD-IQ1_S`, `--moe-cache-mib 4608` | 1×32k / Q8 | **102.3–105.2** (`97.8` code C1) | — | **6.99 GiB** | 243/250 (97.2%; `70.7%` MMLU-Pro)* | 29/30* | RTX 4090 Laptop (7.28 GiB cap) |
| **8 GiB (C8)** | [llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k](../../llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k/) | llama.cpp `UD-IQ1_S`, `--moe-cache-mib 2560` | 8×16k / Q8 | 87.6–99.0 | **159.2** (C8) | **6.90 GiB** | 243/250 (97.2%)* | 29/30* | RTX 4090 Laptop (7.28 GiB cap) |
| **12 GiB (GSQ quality)** | [llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib](../../llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib/) | llama.cpp `GSQ-RCO IQ3_XXS`, `--moe-cache-mib 7936` | 1×32k / Q8 | **86.6–92.9** (`83.1` C1 agg / `87.0` stream) | — | **10.58 GiB** | **243/250** (97.2%; `80.7%` MMLU-Pro) | 29/30 | RTX 4090 Laptop (11.28 GiB cap) |
| **12 GiB (dondon 16G RAM)** | [llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib](../../llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib/) | llama.cpp `dondon Q2_K_S`, `--moe-cache-mib 7936` | 1×32k / Q8 | **101–97.7** (`98.3` C1 agg / `102` stream) | — | **10.65 GiB** | **243/250** (97.2%; `75.0%` MMLU-Pro) | 29/30 | RTX 4090 Laptop (11.28 GiB cap) |
| **12 GiB (max C8)** | [llamacpp/qwen4-35b-a3b-iq1s-12gib](../../llamacpp/qwen4-35b-a3b-iq1s-12gib/) | llama.cpp `UD-IQ1_S` (+ MTP `n=2` variant) | 8×16k / Q8 (or 1×32k + MTP) | 109–115 (**141.6** MTP2‡) | **350** (C8) | **11.20 GiB** (`10.12` MTP2‡) | **243/250** (244 F16) | 29/30 | RTX 4090 Laptop (11.28 GiB cap) |
| **16 GiB (GSQ quality)** | [llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/) | llama.cpp `GSQ-RCO Q3_K_XXS` (+ MTP2 & `IQ3_XXS`) | 4×16k / Q8 (or 1×32k + MTP2) | **103.2** (**141.1** code C1 / `131.1` diverse MTP2) | **247.9** (C4) | **13.74 GiB** (`13.67` MTP2) | **243/250** (97.2%) | 29/30 | RTX 4090 Laptop 16 GB |
| **16 GiB (max C8)** | [llamacpp/qwen4-35b-a3b-iq2s-16gib](../../llamacpp/qwen4-35b-a3b-iq2s-16gib/) | llama.cpp `UD-IQ1_S` / `UD-IQ2_S` | 8×32k (`IQ1_S`) / 8×16k (`IQ2_S`), Q8 | 110 (**162–183** MTP2) / 90–104 | **345** / 297 (C8) | **13.18** / 15.17 GiB | **243/250** (246 MTP2) / 239/250 | 29/30 | RTX 4090 Laptop 16 GB |
| **24 GiB (ggml Q4_K_M)** | [llamacpp/qwen4-35b-a3b-q4km-24gib](../../llamacpp/qwen4-35b-a3b-q4km-24gib/) | llama.cpp `ggml-org Q4_K_M` (all-GPU) | 4×32k / Q8 | **111–104** (`103` C1 / `108` stream) | **223** (C4) | **22.14 GiB** | **244/250** (97.6%; **`82.1%` MMLU-Pro**) | 29/30 | NVIDIA RTX 3090 24 GB |
| **24 GiB (C8 UD-IQ4_XS)** | [llamacpp/qwen4-35b-a3b-iq4xs-24gib](../../llamacpp/qwen4-35b-a3b-iq4xs-24gib/) | llama.cpp `UD-IQ4_XS` (+ MTP `n=2`) | 8×16k / 8×32k / Q8 | 58.5–60.3 (**91.4** MTP2) | **192** (**210.9** MTP2, C8) | ~21 GiB† (39.8 unified) | 242/250 (96.8%) | 29/30 | NVIDIA GB10 128 GB |
| **24 GiB (Vision)** | [llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision](../../llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision/) | llama.cpp `UD-IQ4_XS` + BF16 `mmproj` | 1×16k / Q8 (multimodal ON) | **122.1** | — | **21.10 GiB** | — | pass | NVIDIA RTX 3090 24 GB |
| **32 GiB** | [vllm/qwen4-35b-a3b-nvfp4-32gib](../../vllm/qwen4-35b-a3b-nvfp4-32gib/) | Stock `vLLM 0.35.0` NVFP4 (`trust_remote_code: false`) | 8×32k / FP8 KV | **117–121** | **566** (C8) | **28.4 GiB** | — | pass | RTX 6000 Ada 48 GB (32 GiB fit) |
| **32 GiB (Vision)** | [llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision](../../llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision/) | llama.cpp `UD-Q4_K_XL` + BF16 `mmproj` | 1×131k / Q8 (multimodal ON) | **63.3–78.1** | — | **27.02 GiB** | — | pass | NVIDIA A100-SXM4-80GB (32 GiB fit) |
| **48 GiB (vLLM NVFP4)** | [vllm/qwen4-35b-a3b-nvfp4-48gib](../../vllm/qwen4-35b-a3b-nvfp4-48gib/) | Stock `vLLM 0.35.0` NVFP4 (`trust_remote_code: false`) | 8×131k / FP8 KV | **117–121** | **563** (C8) | **36.4 GiB** | — | pass | RTX 6000 Ada 48 GB |
| **48 GiB (vLLM FP8)** | [vllm/qwen4-35b-a3b-fp8-48gib](../../vllm/qwen4-35b-a3b-fp8-48gib/) | Stock `vLLM 0.35.0` FP8 (`trust_remote_code: false`) | 8×65k / FP8 KV | **112–116** | **458** (C8) | **41.5 GiB** | — | pass | RTX 6000 Ada 48 GB |
| **48 GiB (SGLang)** | [sglang/qwen4-35b-a3b-nvfp4-dflash2-48gib](../../sglang/qwen4-35b-a3b-nvfp4-dflash2-48gib/) | SGLang NVFP4 + DFlash2 + PLE offload | 8×64k / BF16 | 60.2 | **162** (C8) | **41.5 GiB** (54.1 unified) | **245/250 (98.0%)** | 29/30 | NVIDIA GB10 128 GB |
| **48 GiB (Vision)** | [llamacpp/qwen4-35b-a3b-q8kxl-48gib-vision](../../llamacpp/qwen4-35b-a3b-q8kxl-48gib-vision/) | llama.cpp `UD-Q8_K_XL` + BF16 `mmproj` | 1×262k / Q8 (multimodal ON) | **46.4–57.0** | — | **42.33 GiB** | — | pass | NVIDIA A100-SXM4-80GB (48 GiB fit) |
| **80+ GiB (vLLM)** | [vllm/qwen4-35b-a3b-nvfp4-80gib](../../vllm/qwen4-35b-a3b-nvfp4-80gib/) | Stock `vLLM 0.35.0` NVFP4 (`trust_remote_code: false`) | 8×262k / BF16 KV | **124–128** | **693** (C8) | **58.6 GiB** | — | pass | NVIDIA A100-SXM4-80GB |
| **80+ GiB (Vision)** | [llamacpp/qwen4-35b-a3b-q8kxl-80gib-vision](../../llamacpp/qwen4-35b-a3b-q8kxl-80gib-vision/) | llama.cpp `UD-Q8_K_XL` + BF16 `mmproj` | 1×262k / F16 (multimodal ON) | **58.9** | — | **44.88 GiB** | — | pass | NVIDIA A100-SXM4-80GB |
| **Full (100 GiB, GB10)** | [sglang/qwen4-35b-a3b-nvfp4-dflash2](../../sglang/qwen4-35b-a3b-nvfp4-dflash2/) | SGLang NVFP4 + DFlash2 (resident PLE) | 8×131k / BF16 | **74.9** | **205** (C8) | 79.6 GiB (83.8 unified) | 244/250 (97.6%) | 29/30 | NVIDIA GB10 128 GB |

\* 8 GiB recipes serve the same `UD-IQ1_S` checkpoint (`400b9113`) and `q8_0` KV setting evaluated in the 12 GiB C8 run on `llama.cpp 8b8662c` (not re-measured on `5c9cd37` / `--moe-cache-mib`).  
† 24 GiB discrete GPU VRAM estimated from the `19.11 GiB` non-PLE shard (`~18.5 GiB` active after skipped unused `blk.40` MTP tensors) plus `~2.1 GiB` `8×16k` Q8 KV/state/compute overhead; measured on unified-memory GB10 (`39.8 GiB` total unified memory).  
‡ 12 GiB `MTP n=2` figures (`141.6 tok/s`, `10.12 GiB`) come from the [Atomic comparison](../qwen4-35b-a3b-atomic-vs-llamacpp/); on `llama.cpp 1.2.0-dev` (`b13639`), the 8-prompt diverse screen in [Betelgeuse vs. stock llama.cpp](../qwen4-35b-a3b-betelgeuse-vs-llamacpp/) measured `148.84 tok/s` at `10.0 GiB`.  
§ Each 8 GiB `--moe-cache-mib` recipe serves the identical checkpoint and `q8_0` KV cache evaluated on its 12 GiB sibling (`GSQ-RCO IQ3_XXS` `5b8788d1`: `243/250` GSM8K, `29/30` Tools, `113/140 = 80.7%` MMLU-Pro-140; `dondon Q2_K_S` `c0e7b2d8`: `243/250` GSM8K, `29/30` Tools, `105/140 = 75.0%` MMLU-Pro-140).  
Every tested text tier scored **29/30** on the pinned tool-call suite, missing the same single `schedule_meeting` case (0 HTTP errors across all runs).

## Which recipe to pick

- **8 GiB GPU:** Pick [qwen4-35b-a3b-gsq-iq3xxs-8gib](../../llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib/) (`--moe-cache-mib 4224`, `86.3–81.8 tok/s`, **`6.96 GiB`** VRAM, `+28 GiB` RAM, **`80.7%` MMLU-Pro-140**) for peak hard-task accuracy, or [qwen4-35b-a3b-dondon-q2ks-8gib](../../llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib/) (`--moe-cache-mib 4096`, **`93.8–91.9 tok/s`**, **`6.90 GiB`** VRAM, **`+20 GiB` RAM**, `75.0%` MMLU-Pro-140) on lower-RAM hosts. For 8 concurrent slots on `UD-IQ1_S` (`70.7%` MMLU-Pro-140, [artifact](../../llamacpp/qwen4-35b-a3b-iq1s-12gib/bench/accuracy/mmlu_pro.json)), see [qwen4-35b-a3b-iq1s-8gib-8x16k](../../llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k/) (`159.2 tok/s` C8, `6.90 GiB`).
- **12 GiB GPU:** Pick [qwen4-35b-a3b-gsq-iq3xxs-12gib](../../llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib/) (`--moe-cache-mib 7936`, **`86.6–92.9 tok/s`**, **`10.58 GiB`** VRAM, `+26 GiB` RAM, **`80.7%` MMLU-Pro-140**) for peak hard-task accuracy, or [qwen4-35b-a3b-dondon-q2ks-12gib](../../llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib/) (`--moe-cache-mib 7936`, **`101–97.7 tok/s`**, **`2,683 tok/s`** prefill, **`10.65 GiB`** VRAM, **`+16 GiB` RAM**, `75.0%` MMLU-Pro-140) for lower-RAM hosts and fastest single-stream prefill. For 8 concurrent streams on `UD-IQ1_S`, see [qwen4-35b-a3b-iq1s-12gib](../../llamacpp/qwen4-35b-a3b-iq1s-12gib/) (`deployment-8x16k.yaml`, `350 tok/s` C8, `11.20 GiB`).
- **16 GiB GPU:** Pick [qwen4-35b-a3b-gsq-q3kxxs-16gib](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/) — `deployment-iq3xxs.yaml` (`GSQ-RCO IQ3_XXS`, `14.06 GiB`, `102.5 tok/s`) for verified BF16-level single-stream fidelity, or `deployment.yaml` / `deployment-mtp2.yaml` (`GSQ-RCO Q3_K_XXS`, `4×16k` `247.9 tok/s` C4 at `13.74 GiB` or `1×32k + MTP n=2` `141.1` code C1 at `13.67 GiB`). For max `345 tok/s` C8 on `UD-IQ1_S`, see [qwen4-35b-a3b-iq2s-16gib](../../llamacpp/qwen4-35b-a3b-iq2s-16gib/).
- **24 GiB GPU:** Pick [qwen4-35b-a3b-q4km-24gib](../../llamacpp/qwen4-35b-a3b-q4km-24gib/) (`ggml-org Q4_K_M`, `4×32k`, **`111–104 tok/s`** C1 / **`223 tok/s`** C4 on RTX 3090, **`22.14 GiB`**, **`82.1%` MMLU-Pro-140 / `97.6%` GSM8K**) for top quality and speed; pick [qwen4-35b-a3b-iq4xs-24gib](../../llamacpp/qwen4-35b-a3b-iq4xs-24gib/) for 8-stream (`8×16k`/`8×32k`) concurrency, or [qwen4-35b-a3b-iq4xs-24gib-vision](../../llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision/) (`21.10 GiB` on RTX 3090) for multimodal vision.
- **32–80+ GiB discrete GPU:** Pick stock `vLLM 0.35.0` zero-remote-code NVFP4 ([32 GiB](../../vllm/qwen4-35b-a3b-nvfp4-32gib/) · [48 GiB](../../vllm/qwen4-35b-a3b-nvfp4-48gib/) · [80+ GiB](../../vllm/qwen4-35b-a3b-nvfp4-80gib/), `117–128` C1 / `563–693` C8) for text, or the `llama.cpp` vision recipes ([32 GiB Q4_K_XL](../../llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision/) · [48 GiB Q8_K_XL](../../llamacpp/qwen4-35b-a3b-q8kxl-48gib-vision/) · [80 GiB Q8_K_XL F16-KV](../../llamacpp/qwen4-35b-a3b-q8kxl-80gib-vision/)) for multimodal input.
- **96–128+ GiB unified memory (GB10):** Pick [qwen4-35b-a3b-nvfp4-dflash2](../../sglang/qwen4-35b-a3b-nvfp4-dflash2/) for resident PLE + DFlash2 (`74.9` C1 / `205` C8, flat `62.0 tok/s` at 64k).

## Deep-dive comparisons

### Betelgeuse `v0.10.1` (DFlash2 + GSQ-RCO) vs. stock `llama.cpp` across 8–16 GiB

Claim decomposition, 12 GiB DFlash2 vs. embedded MTP `n=2` head-to-head, 8 GiB `--moe-cache-mib` upgrade, and 16 GiB GSQ-RCO (`Q3_K_XXS` vs. `IQ3_XXS`): [comparisons/qwen4-35b-a3b-betelgeuse-vs-llamacpp/](../qwen4-35b-a3b-betelgeuse-vs-llamacpp/).

### Atomic Engine `v0.1.66-r5` vs. `llama.cpp` (+MTP) across 8–24 GiB

Full report, concurrency breakdown, GB10 MTP sweep, and pinned GSM8K (250) + tool-call (30) scores: [comparisons/qwen4-35b-a3b-atomic-vs-llamacpp/](../qwen4-35b-a3b-atomic-vs-llamacpp/).

![Qwen4-35B-A3B: Atomic Engine r5 vs. llama.cpp (+MTP)](../qwen4-35b-a3b-atomic-vs-llamacpp/bench/summary/summary-wide-dark.png)

### llama.cpp GGUF across 8, 12, and 16 GiB

Full report, failure logs, and per-run JSONs: [comparisons/qwen4-35b-a3b-llamacpp/](../qwen4-35b-a3b-llamacpp/).

![Qwen4-35B-A3B on 8, 12, and 16 GiB GPUs](../qwen4-35b-a3b-llamacpp/bench/summary/summary-wide-dark.png)

### SGLang NVFP4: DFlash2 vs. 48 GiB PLE offload vs. drafts-off baseline

Full report and `shardiolabs-bench` artifacts: [comparisons/qwen4-35b-a3b-sglang/](../qwen4-35b-a3b-sglang/).

![Qwen4-35B-A3B SGLang NVFP4 summary](../qwen4-35b-a3b-sglang/bench/summary/summary-wide-dark.png)
