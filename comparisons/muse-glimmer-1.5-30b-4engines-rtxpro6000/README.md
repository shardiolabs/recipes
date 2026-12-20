# Muse-Glimmer-1.5-30B — 4-Engine Comparison (vLLM, SGLang, llama.cpp, TensorFold) & 48–96 GiB Tiers

Head-to-head benchmark of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, ~29.6B dense hybrid SWA-2048/global multimodal LM, Apache 2.0) across **all four inference engines (`vLLM`, `SGLang`, `llama.cpp`, and `TensorFold`)** in both **4-bit quantized + DFlash-2** and **unquantized `BF16`**, plus **48 / 80 / 96 GiB** tier scaling, measured on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB`** (SM120, CUDA `13.2`) with `shardiolabs-bench 0.3.1` (`2026-12-20`).

> Companion to the [`8–32 GiB` RTX 5090 tier ladder](../muse-glimmer-1.5-30b-tiers-rtx5090/) (`8 / 12 / 16 / 24 / 32 GiB`).

## Executive Summary — Which Engine Wins Where

| Workload / Priority | Winning Recipe | Key Measured Result on RTX PRO 6000 Blackwell |
|---|---|---|
| **Peak concurrent throughput (`C8`) & prefill** | [`vllm/muse-glimmer-1.5-30b-nvfp4-48gib`](../../vllm/muse-glimmer-1.5-30b-nvfp4-48gib/) · [`80gib`](../../vllm/muse-glimmer-1.5-30b-nvfp4-80gib/) | **`857 tok/s` C8 agg** (`134 tok/s/stream`), **`12,059 tok/s`** peak prefill (`2.62 s` 30k TTFT), text-only |
| **Fastest single-stream (`C1`) & lowest VRAM** | [`tensorfold/muse-glimmer-1.5-30b-int4-24gib`](../../tensorfold/muse-glimmer-1.5-30b-int4-24gib/) | **`227 tok/s` C1 median** (`306 tok/s` peak, `32.0%` acceptance) in just **`17.37 GiB` peak VRAM** (`65k` ctx) |
| **Multimodal (`Vision ON`) + lowest C8 TTFT** | [`sglang/muse-glimmer-1.5-30b-nvfp4-48gib`](../../sglang/muse-glimmer-1.5-30b-nvfp4-48gib/) · [`80gib`](../../sglang/muse-glimmer-1.5-30b-nvfp4-80gib/) | **`537–555 tok/s` C8 agg**, **`90–104 ms` C8 TTFT p50**, flat **`123–134 tok/s`** at `60k`, full ViT-G/14 vision ON |
| **Fastest `30k–60k` decode, `1M` F16 KV, `7 s` boot** | [`llamacpp/muse-glimmer-1.5-30b-q4k-48gib`](../../llamacpp/muse-glimmer-1.5-30b-q4k-48gib/) · [`80gib`](../../llamacpp/muse-glimmer-1.5-30b-q4k-80gib/) | **`144 tok/s` at `30k` / `136 tok/s` at `60k`**, **`7 s` cold start**, **`8×128k` (`1M`) F16 KV** in `34.32 GiB`, vision ON |
| **Unquantized `BF16` (`96 GiB`)** | [`sglang/muse-glimmer-1.5-30b-bf16-96gib`](../../sglang/muse-glimmer-1.5-30b-bf16-96gib/) | Beats vLLM BF16 on prefill (`6,654` vs `6,306`), 60k decode (`60.6` vs `39.5`, **`+53.5%`**), `C8` (`358` vs `322`, **`+11.1%`**), and `C8` TTFT (`141` vs `332 ms`), with vision ON |

## 1. Quantized 4-Engine Head-to-Head (`48 GiB` / `32 GiB` Tiers)

Full tables & interactive HTML report: [bench/quant-4engines/summary.md](bench/quant-4engines/summary.md) · [bench/quant-4engines/report.html](bench/quant-4engines/report.html).

| Recipe | Engine / Version | Format / KV | Vision | Idle / Peak VRAM | Start | Decode `0.5k / 8k / 30k / 60k` (tok/s) | Peak Prefill (tok/s) | Concurrency Med Agg `C1 / C2 / C4 / C8` (tok/s) | C8 TTFT p50 |
|---|---|---|---|---:|---:|---|---:|---|---:|
| [vllm-nvfp4-48gib](../../vllm/muse-glimmer-1.5-30b-nvfp4-48gib/) | `vLLM 0.35.0` | `NVFP4` + DF2, `BF16` KV (`131k`) | Off | `43.51 / 46.78 GiB` | `253 s` | **`204`** `/ 120 / 122 / 75.4` | **`12,059`** | `195 / 357 / 546 /` **`857`** | `0.178 s` |
| [sglang-nvfp4-48gib](../../sglang/muse-glimmer-1.5-30b-nvfp4-48gib/) | `SGLang fe4a794a` | `NVFP4` + DF2, `BF16` KV (`131k`) | **On** | `45.85 / 48.71 GiB` | `211 s` | `154 / 135 / 132 / 123` | `6,119` | `167 / 266 / 408 / 537` | **`0.104 s`** |
| [llamacpp-q4k-48gib](../../llamacpp/muse-glimmer-1.5-30b-q4k-48gib/) | `llama.cpp 1.2.0-dev` | `Q4_K` + DF2, `F16` KV (`8×64k`) | **On** | `27.67 / 27.82 GiB` | **`7 s`** | `169 / 127 /` **`144 / 136`** | `4,257` | `161 / 224 / 187 / 283` | `0.243 s` |
| [tensorfold-int4-24gib](../../tensorfold/muse-glimmer-1.5-30b-int4-24gib/) | `TensorFold PR#10942` | `INT4` + DF2 (`65k`, `C1`) | Off | **`17.36 / 17.37 GiB`** | `48 s` | `202 /` **`141`** `/ 103 / 78.1` | `4,269` | **`227`** *(C1 only; 306 pk)* | `0.068 s` *(C1)* |
| [tensorfold-int4-c8](../../tensorfold/muse-glimmer-1.5-30b-int4-24gib/deployment-c8-nodraft.yaml) | `TensorFold PR#10942` | `INT4` plain (`65k`, `C1–C8`) | Off | `22.00 / 22.00 GiB` | `42 s` | `83.9 / 67.3 / 52.5 / 37.2` | `4,298` | `84.0 / 154 / 262 / 406` | `0.165 s` |

![4-engine quantized summary](bench/quant-4engines/summary/summary-wide.png)
![4-engine quantized decode vs context](bench/quant-4engines/charts/context-decode_tps.png)
![4-engine quantized concurrency aggregate](bench/quant-4engines/charts/concurrency-aggregate_tps.png)
![4-engine quantized peak memory](bench/quant-4engines/charts/context-memory_peak_gib.png)

## 2. Unquantized `BF16` 3-Engine Head-to-Head (`96 GiB` Tier)

Full tables & interactive HTML report: [bench/bf16-3engines/summary.md](bench/bf16-3engines/summary.md) · [bench/bf16-3engines/report.html](bench/bf16-3engines/report.html).

| Recipe | Engine / Version | Speculative | Vision | Idle / Peak VRAM | Start | Decode `0.5k / 8k / 30k / 60k` (tok/s) | Peak Prefill (tok/s) | Concurrency Med Agg `C1 / C2 / C4 / C8` (tok/s) | C8 TTFT p50 |
|---|---|---|---|---:|---:|---|---:|---|---:|
| [sglang-bf16-96gib](../../sglang/muse-glimmer-1.5-30b-bf16-96gib/) | `SGLang fe4a794a` | BF16 DFlash-2 | **On** | `85.98 / 90.53 GiB` | `269 s` | **`71.8 / 62.6 / 55.9 / 60.6`** | **`6,654`** | `69.1 / 132 / 204 /` **`358`** | **`0.141 s`** |
| [vllm-bf16-96gib](../../vllm/muse-glimmer-1.5-30b-bf16-96gib/) | `vLLM 0.35.0` | BF16 DFlash-2 | Off | `82.97 / 86.32 GiB` | `256 s` | `67.7 / 60.7 / 54.4 / 39.5` | `6,306` | **`80.7`** `/ 128 / 215 / 322` | `0.332 s` |
| [tensorfold-bf16-96gib](../../tensorfold/muse-glimmer-1.5-30b-bf16-96gib/) | `TensorFold PR#10942` | `--no-drafts` | Off | **`60.37 / 60.93 GiB`** | **`129 s`** | `24.8 / 23.1 / 21.1 / 18.0` | `4,628` | `24.6 / 47.2 / 88.4 / 157` | `0.508 s` |

*(Stock TensorFold `1.4.7` BF16 baseline without PR `#10942`'s FlashAttention-2 MMA kernel dropped from `13.6 tok/s` at `0.5k` to `6.35 tok/s` at `2k` and `4.2 tok/s` at `8k`; PR `#10942` delivers a **`5.5×` speedup at `8k`**.)*

![3-engine BF16 summary](bench/bf16-3engines/summary/summary-wide.png)
![3-engine BF16 decode vs context](bench/bf16-3engines/charts/context-decode_tps.png)
![3-engine BF16 concurrency aggregate](bench/bf16-3engines/charts/concurrency-aggregate_tps.png)

## 3. Tier Scaling Across `32 / 48 / 80 GiB` on RTX PRO 6000 Blackwell

| Engine | Tier | Context / KV | Idle / Peak VRAM | Decode `0.5k / 30k / 60k` (tok/s) | C1 / C8 Med Agg (tok/s) |
|---|---|---|---:|---|---|
| `vLLM 0.35.0` | [48 GiB NVFP4](../../vllm/muse-glimmer-1.5-30b-nvfp4-48gib/) | `131k`, `BF16` KV | `43.51 / 46.78 GiB` | `204 / 122 / 75.4` | `195 / 857` |
| `vLLM 0.35.0` | [80 GiB NVFP4](../../vllm/muse-glimmer-1.5-30b-nvfp4-80gib/) | `262k`, `BF16` KV | `73.90 / 77.17 GiB` | `204 / 122 / 75.5` | `195 / 793` |
| `SGLang fe4a794a` | [48 GiB NVFP4](../../sglang/muse-glimmer-1.5-30b-nvfp4-48gib/) | `131k`, `BF16` KV, Vision | `45.85 / 48.71 GiB` | `154 / 132 / 123` | `167 / 537` |
| `SGLang fe4a794a` | [80 GiB NVFP4](../../sglang/muse-glimmer-1.5-30b-nvfp4-80gib/) | `262k`, `BF16` KV, Vision | `77.21 / 80.15 GiB` | `154 / 135 / 134` | `154 / 555` |
| `llama.cpp 1.2.0-dev` | `32 GiB Q4_K` (`8×32k`) | `262k` total `F16` KV, Vision | `24.42 / 24.57 GiB` | `169 / 144 / —` | `161 / 273` |
| `llama.cpp 1.2.0-dev` | [48 GiB Q4_K](../../llamacpp/muse-glimmer-1.5-30b-q4k-48gib/) (`8×64k`) | `524k` total `F16` KV, Vision | `27.67 / 27.82 GiB` | `169 / 144 / 136` | `161 / 283` |
| `llama.cpp 1.2.0-dev` | [80 GiB Q4_K](../../llamacpp/muse-glimmer-1.5-30b-q4k-80gib/) (`8×128k`) | `1.05M` total `F16` KV, Vision | `34.17 / 34.32 GiB` | `169 / 144 / 135` | `160 / 252` |

## Key Takeaways

1. **NVFP4 on SM120 vs BF16 flips the vLLM–SGLang winner:** On NVFP4, vLLM dispatches all 104 MLP layers to native Blackwell FP4 Tensor Cores (`FlashInferCutlassNvFp4LinearKernel`) while SGLang PR `#59492` falls back to Marlin `W4A16`, giving vLLM a **`1.97×` prefill lead** (`12,059` vs `6,119 tok/s`) and **`1.60×` C8 lead** (`857` vs `537 tok/s`). On unquantized **BF16**, that kernel gap disappears and **SGLang beats vLLM** across prefill, `60k` decode (`+53.5%`), `C8` aggregate (`+11.1%`), and `C8` TTFT (`-57.6%`) — with vision active.
2. **TensorFold PR `#10942` is the efficiency leader for single-user interactive coding:** Packing `fractional_q4` weights + DFlash-2 + `65k` KV into **`17.37 GiB` peak VRAM** while achieving **`227 tok/s` C1 median** (`306 tok/s` peak) makes it the fastest single-stream option on `24–32 GiB` GPUs. Its current limitations are single-stream-only tree drafting (`ChainsOnly` at `--parallel > 1`) and missing `json_schema` support.
3. **`llama.cpp 1.2.0-dev` owns startup time, long-context decode stability, and F16 KV capacity:** `7 s` startup, flat `136 tok/s` at `60k`, multimodal vision ON, and **`8 × 128k` (`1M`) unquantized `F16` KV** in `34.32 GiB` peak VRAM.
