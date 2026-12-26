# Hy4.1-Flash (220B-A12B) — Complete 12-Band Sweep & Multi-Engine Report

End-to-end qualification of **Hy4.1-Flash** ([`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash), `220B` total / `~12B` active multimodal LatentMoE + `63.5B` Engram + `0.43B` SigLIP2 ViT + `0.85B` DFly2.1 drafter, `1M` native context, Tencent Hy License) across **all twelve hardware VRAM bands (`8`, `12`, `16`, `24`, `32`, `36`, `48`, `64`, `80`, `96 GiB`, `1× GB10 128 GiB`, and `1× H200 141 GB`)** on **`llama.cpp`** and **`vLLM`**, measured through **[Keystone](https://github.com/shardiolabs/keystone) `0.6.0`** and `shardiolabs-bench 0.3.2` on `2026-12-26`.

[Full 12-band interactive report](bench/all-tiers/report.html) · [Tables](bench/all-tiers/summary.md) · [CSV](bench/all-tiers/data.csv) · [Branded summary card (light)](bench/all-tiers/summary/summary-wide.png) · [(dark)](bench/all-tiers/summary/summary-wide-dark.png) · [Branded decode curves (light)](bench/all-tiers/summary/decode-curves-wide.png) · [(dark)](bench/all-tiers/summary/decode-curves-wide-dark.png)

![Shardio Labs decode curves: Hy4.1-Flash all 12 VRAM bands (0.5k to 110k context)](bench/all-tiers/summary/decode-curves-wide.png)

![Shardio Labs summary: Hy4.1-Flash 48 GiB to 1x H200 (llama.cpp & vLLM)](bench/high-vram/summary/summary-wide.png)

![Shardio Labs summary: Hy4.1-Flash 8 to 36 GiB VRAM tiers (llama.cpp)](bench/small-cards/summary/summary-wide.png)

## Master Matrix (All 12 Tested Recipes)

> **Contract note:** All 12 recipes record `contract_pass: false` under `verify_chat_contract.py` (every `llama.cpp` recipe fails `thinking_off` with `reasoning_effort_no_think` unless using `chat_template_kwargs`, native `16 GiB` is `3/6` with `56k` retrieval failing, and `vLLM` is `4/6` with `1` unsupported). See each recipe's `README.md` for full contract & probe details.

| VRAM Band | Recipe | Engine & Quant | Context & Conc. | Measured Hardware | Peak Memory | Warm Start | Decode `0.5k / 8k / 30k / 60k / 110k` (tok/s) | Prefill `8k / 60k / 110k` (tok/s) | Vision | Accuracy |
|---|---|---|---|---|---:|---:|---|---:|---|---|
| **8 GiB** | [hy4.1-flash-iq1s-8gib](../../llamacpp/hy4.1-flash-iq1s-8gib/) | `llama.cpp` `GSQ-RCO IQ1_S` (`--cpu-moe`, regex CPU overrides) | `1×32k` `q8_0` | Projected (`RTX PRO 6000 Max-Q`) | `6.30 GiB` VRAM | `3 s` | `17.6 / 13.2 / 13.4 / — / —` | `441 / — / —` | Off | GSM8K `96.4%`, Tools `30/30` *(shared `IQ1_S`)* |
| **12 GiB** | [hy4.1-flash-iq2xxs-12gib](../../llamacpp/hy4.1-flash-iq2xxs-12gib/) | `llama.cpp` `GSQ-RCO IQ2_XXS` (`--moe-cache-mib 2048`) | `1×64k` `q8_0` | Projected (`RTX PRO 6000 Max-Q`) | `10.97 GiB` VRAM | `4 s` | `23.1 / 23.1 / 23.3 / 20.5 / —` | `435 / 443 / —` | Off | Tools `30/30` *(shared `IQ2_XXS`)* |
| **16 GiB** | [hy4.1-flash-iq2xxs-16gib](../../llamacpp/hy4.1-flash-iq2xxs-16gib/) | `llama.cpp` `GSQ-RCO IQ2_XXS` (`--moe-cache-mib 4800`) | `1×64k` `q8_0` | Native `1× RTX 5060 Ti 16 GB` | `13.19 GiB` VRAM | `19 s` | `15.8 / 14.8 / 13.3 / 11.0 / —` | `198 / 182 / —` | Off | Tools `30/30` *(shared `IQ2_XXS`)* |
| **24 GiB** | [hy4.1-flash-iq2xxs-24gib](../../llamacpp/hy4.1-flash-iq2xxs-24gib/) | `llama.cpp` `GSQ-RCO IQ2_XXS` (`--moe-cache-mib 11264`) | `1×131k` `q8_0` | Native `1× RTX PRO 4000 24 GB` | `20.33 GiB` VRAM | `22 s` | `24.8 / 24.0 / 22.7 / 19.2 / 15.8` | `265 / 263 / 253` | Off | **Tools `30/30 (100%)`** |
| **32 GiB** | [hy4.1-flash-iq1s-32gib](../../llamacpp/hy4.1-flash-iq1s-32gib/) | `llama.cpp` `GSQ-RCO IQ1_S` (`--moe-cache-mib 19456`) | `1×131k` `q8_0` | Projected (`RTX PRO 6000 Max-Q`) | `28.55 GiB` VRAM | `5 s` | `69.8 / 67.1 / 57.4 / 48.9 / 39.5` | `983 / 929 / 894` | Off | GSM8K `96.4%`, Tools `30/30` *(shared `IQ1_S`)* |
| **36 GiB** | [hy4.1-flash-iq1s-36gib](../../llamacpp/hy4.1-flash-iq1s-36gib/) | `llama.cpp` `GSQ-RCO IQ1_S` (`--moe-cache-mib 23040`) | `1×131k` `q8_0` | Projected (`RTX PRO 6000 Max-Q`) | `32.05 GiB` VRAM | `5 s` | `71.8 / 68.8 / 59.2 / 49.9 / 40.1` | `1,165 / 1,105 / 1,052` | Off | GSM8K `96.4%`, Tools `30/30` *(shared `IQ1_S`)* |
| **48 GiB** | [hy4.1-flash-iq1s-48gib](../../llamacpp/hy4.1-flash-iq1s-48gib/) | `llama.cpp` `GSQ-RCO IQ1_S` (**All-GPU trunk**, SSD Engram) | `1×131k` `q8_0` | Native `1× RTX 6000 Ada 48 GB` | `38.76 GiB` VRAM (`4.1 GiB` RAM) | **`5 s`** | `64.2 / 60.4 / 54.5 / 48.0 / 36.0` | `1,883 / 1,665 / 1,536` | Off | **GSM8K `241/250 (96.4%)`**, **Tools `30/30 (100%)`** |
| **64 GiB** | [hy4.1-flash-iq2m-64gib](../../llamacpp/hy4.1-flash-iq2m-64gib/) | `llama.cpp` `Xylolabs IQ2_M` + `mmproj-BF16` (**All-GPU trunk**, SSD Engram) | `1×131k` `q8_0` | Projected (`RTX PRO 6000 Max-Q`) | `56.10 GiB` VRAM | `9 s` | `73.3 / 69.1 / 59.6 / 50.5 / 40.3` | `1,987 / 1,793 / 1,647` | **On** (`3/5`) | **GSM8K `243/250 (97.2%)`**, **Tools `28/30 (93.3%)`** |
| **80 GiB** | [hy4.1-flash-iq3s-80gib](../../llamacpp/hy4.1-flash-iq3s-80gib/) | `llama.cpp` `Xylolabs IQ3_S` + `mmproj-BF16` (**All-GPU trunk**, SSD Engram) | `1×131k` `q8_0` | Native `1× A100-SXM4-80GB` | `70.93 GiB` VRAM | `11 s` | `48.4 / 45.9 / 39.8 / 34.0 / 26.9` | `1,064 / 1,009 / 883` | **On** (`4/5`) | **GSM8K `243/250 (97.2%)`**, **Tools `28/30 (93.3%)`** |
| **96 GiB** | [hy4.1-flash-iq4xs-96gib](../../llamacpp/hy4.1-flash-iq4xs-96gib/) | `llama.cpp` `Xylolabs IQ4_XS` + `mmproj-BF16` (**All-GPU trunk**, SSD Engram) | `1×131k` `q8_0` | Native `1× RTX PRO 6000 Max-Q 96 GB` | `84.67 GiB` VRAM | `10 s` | `76.5 / 71.7 / 61.7 / 52.1 / 41.3` | `2,166 / 1,957 / 1,787` | **On** (`4/5`) | **GSM8K `242/250 (96.8%)`**, **Tools `29/30 (96.7%)`** |
| **1× GB10** | [hy4.1-flash-iq3s-gb10](../../llamacpp/hy4.1-flash-iq3s-gb10/) | `llama.cpp` `Xylolabs IQ3_S` + `mmproj-BF16` (Unified RAM) | `1×131k` `q8_0` | Native `1× DGX Spark GB10 128 GB` | `110 GiB` unified (`11 GiB` free) | `31 s` | `21.3 / 20.2 / 17.0 / 13.5 / 10.4` | `593 / 539 / 497` | **On** (`4/5`) | GSM8K `97.2%`, Tools `93.3%` *(shared `IQ3_S`)* |
| **1× H200** | [hy4.1-flash-int4-1xh200](../../vllm/hy4.1-flash-int4-1xh200/) | **`vLLM`** `tencent/Hy4.1-flash-INT4` + **`DFly2.1` (`k=7`)** + Vision (CPU Engram) | **`C8` × `131k`** (`1.18M` KV) | Native `1× NVIDIA H200 141 GB` | `125.79 GiB` VRAM (`+130.9 GiB` RAM) | `336 s` | **`176 / 180 / 169 / 202 / 146`** (**`479` C8 agg**) | **`11,869 / 17,175 / 17,181`** | **On** (`3/5`) | **GSM8K `239/250 (95.6%)`**, **Tools `28/30 (93.3%)`** |

## 1. Small & Mid-Range GPU Ladder (`8 → 36 GiB`, `llama.cpp`)

Full bundle: [bench/small-cards/summary.md](bench/small-cards/summary.md) · [bench/small-cards/report.html](bench/small-cards/report.html) · [dark summary card](bench/small-cards/summary/summary-wide-dark.png).

![8-36 GiB decode speed](bench/small-cards/charts/context-decode_tps.png)

![8-36 GiB prompt processing](bench/small-cards/charts/context-prompt_tps.png)

![8-36 GiB peak VRAM](bench/small-cards/charts/context-memory_peak_gib.png)

- **Every tier clears Keystone `0.6.0`'s strict 8% standalone GPU reserve:** `6.30 GiB` (`8 GiB`), `10.97 GiB` (`12 GiB`), `13.19 GiB` (`16 GiB`), `20.33 GiB` (`24 GiB`), `28.55 GiB` (`32 GiB`), `32.05 GiB` (`36 GiB`).
- **`32 GiB` & `36 GiB` projected fits hit `69.8–71.8 tok/s` on the RTX PRO 6000 Max-Q host:** Caching `19–22.5 GiB` of `IQ1_S` MoE experts on GPU (`--moe-cache-mib 19456` / `23040`) captures ~68–80% of the active expert working set in VRAM with `5 s` warm starts and `110k` retrieval PASS. *(Caveat for all five projected bands — `8`, `12`, `32`, `36`, and `64 GiB`: VRAM footprints clear each target tier's 8% reserve, but decode/prefill speeds reflect the RTX PRO 6000 Max-Q GPU and multi-channel DDR5 server host rather than native consumer cards, as seen when projected `12 GiB` at `23.1 tok/s` outpaces native `16 GiB` RTX 5060 Ti at `15.8 tok/s`.)*

## 2. All-GPU & Datacenter Ladder (`48 GiB → 1× H200`, `llama.cpp` & `vLLM`)

Full bundle: [bench/high-vram/summary.md](bench/high-vram/summary.md) · [bench/high-vram/report.html](bench/high-vram/report.html) · [dark summary card](bench/high-vram/summary/summary-wide-dark.png).

![48 GiB to 1x H200 decode speed](bench/high-vram/charts/context-decode_tps.png)

![48 GiB to 1x H200 prompt processing](bench/high-vram/charts/context-prompt_tps.png)

![48 GiB to 1x H200 peak memory](bench/high-vram/charts/context-memory_peak_gib.png)

- **SSD-mapped Engram (`--override-tensor per_layer_token_embd.weight=CPU`) unlocks 100% All-GPU MoE serving from `48 GiB` through `96 GiB`:**
  - **`48 GiB`** (`GSQ-RCO IQ1_S`): `38.76 GiB` VRAM + only `4.1 GiB` RAM, `64.2 tok/s`, **GSM8K `96.4%`**, **Tools `30/30`**.
  - **`64 GiB`** (`Xylolabs IQ2_M` + Vision): `56.10 GiB` VRAM, `73.3 tok/s`, **GSM8K `97.2%`**, **Tools `28/30`**.
  - **`80 GiB`** (`Xylolabs IQ3_S` + Vision on A100-80GB): `70.93 GiB` VRAM, `48.4 tok/s`, **GSM8K `97.2%`**, **`5/5` tool probes**, `4/5` vision.
  - **`96 GiB`** (`Xylolabs IQ4_XS` + Vision on RTX PRO 6000): `84.67 GiB` VRAM, **`76.5 tok/s`** (`2,166 tok/s` prefill), **KL `0.0164`**, **GSM8K `96.8%`**, **Tools `29/30 (96.7%)`**, `4/5` vision.
- **Single-GPU `1× H200` `vLLM` (`INT4 + DFly2.1` + Vision) dominates throughput & concurrency:**
  - CPU-offloaded Engram (`+130.9 GiB` RAM) fits all `93.23 GiB` INT4/FP8 weights + `1,180,053` KV tokens (`9.00× 131k`) + FULL `DFly2.1` CUDA graphs (`k=7`, `32.6%` accept across `72,663` drafts) inside **`125.79 GiB` VRAM**.
  - Delivers **`2.3×–3.9×` faster single-stream decode** than `96 GiB` `llama.cpp` (`176–202 tok/s` vs. `76.5–52.1 tok/s`), **`8.8×–9.6×` faster long-context prefill** (`17,181` vs. `1,787 tok/s` at `110k`, cutting `110k` TTFT from `62.0 s` down to **`6.45 s`**), and scales to **`479 tok/s` aggregate at `C8`**.

## 3. Full 12-Band Overlay

![Shardio Labs summary: All 12 Hy4.1-Flash bands](bench/all-tiers/summary/summary-wide.png)

## 4. Full Engine, Checkpoint & Drafter Evaluation Matrix

| Engine | Checkpoint / Drafter | Hardware Tested | Stage | Outcome & Exact Evidence |
|---|---|---|---|---|
| **`llama.cpp 1.2.0-dev`** (`b65472f` / `9835ebd`) | `AtomicChat` `GSQ-RCO IQ1_S` / `IQ2_XXS`, `Xylolabs` `IQ2_M` / `IQ3_S` / `IQ4_XS` + `mmproj-BF16` | RTX 5060 Ti, RTX PRO 4000, RTX 6000 Ada, A100-80GB, RTX PRO 6000 96GB, 1× GB10 | **Qualified & shipped (11 recipes)** | Covers every tier from `8 GiB` (`6.30 GiB` VRAM) to `96 GiB` (`84.67 GiB` All-GPU `IQ4_XS` Vision) and `1× GB10` (`110 GiB` unified). Single-stream (`C1`) due to `hy_v4_flash` forcing `kv_unified=true` when `n_seq_max > 1`. |
| **`vLLM`** (`vllm/vllm-openai:hy41-flash`, `0.1.dev28226+gfb3ddf7fb.d20261222.cu130`) | `tencent/Hy4.1-flash-INT4` (`511b3709`) + bundled **`DFly2.1`** (`k=7`) + Vision | 1× NVIDIA H200 (`141 GB` / `140.4 GiB`, `2.0 TiB` RAM) | **Qualified & shipped** | Single-GPU `TP=1` fit via CPU-offloaded Engram (`125.79 GiB` VRAM + `130.9 GiB` RAM, `1.18M` KV = `9.00× 131k`), `176–202–146 tok/s`, **`479 tok/s` C8**, **`6.45 s` `110k` TTFT**, GSM8K `239/250`, Tools `28/30`. Requires `VLLM_DISABLED_KERNELS=CutlassW4A8LinearKernel` + `VLLM_DEEP_GEMM_WARMUP=skip`. |
| `llama.cpp 1.2.0-dev` | `Xylolabs/Hy4.1-flash-GGUF` `Q4_K_M` (`125.26 GiB` with `mmproj`; `124.29 GiB` without) | 1× GB10 (`121 GiB` usable) | Fit | **Pruned (fit):** Exceeds 1× GB10 usable unified memory (`121 GiB`) and fails Keystone's static weight check. |
| `llama.cpp 1.2.0-dev` | External `DFly2.1` GGUF drafter (`hy_v4_next_dfly`) | — | Support | **Pruned (engine support):** `llama.cpp` does not support the `hy_v4_next_dfly` drafter architecture. |
| `SGLang` (`lmsysorg/sglang:hy4.1-flash`) | `RadixArk/Hy4.1-flash-NVFP4` (`1e84bce5`, `226.98 GB`) | 2× RTX PRO 6000 Blackwell (`96 GiB` each) | Fit / Startup | **Pruned for `2× 96 GiB` (VRAM fit):** `sglang/srt/models/hunyuan_v4_flash.py:1179` (`FlashEngramEmbedding`) has **no CPU offload**, placing `48.507 GiB` NVFP4 backbone + `63.5 GiB` BF16 Engram = `~112 GiB`/GPU at `TP=2` (exceeds `95 GiB`/card; requires `4× 96 GiB` or `2× H200/B200`). |
| `TensorFold` | `hy_v4_flash` | — | Support | **Pruned (support):** No `hy_v4_flash` INT4/NVFP4 CUDA backend; single-rank FP8 backbone (`~148 GiB`+) exceeds single 80–96 GiB cards and 1× GB10. |
