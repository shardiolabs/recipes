# Muse-Glimmer-1.5-30B — Cross-Tier (8–32 GiB) & Three-Engine Comparison

End-to-end benchmark of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, ~29.6B dense hybrid SWA-2048/global multimodal LM, Apache 2.0) across **five GPU VRAM tiers (`8`, `12`, `16`, `24`, and `32 GiB`)** and **all three upstream engines (`llama.cpp`, `SGLang`, and `vLLM`)**, measured on a single **NVIDIA GeForce RTX 5090 32 GB** (SM120, 28 vCPUs, 94 GB RAM) with [Keystone](https://github.com/shardiolabs/keystone) `0.5.0` and `shardiolabs-bench 0.3.1` (`2026-12-18`–`2026-12-19`).

## Executive Summary — Which Recipe to Pick

| Target GPU | Best Throughput (Text-Only) | Best Multimodal (Vision ON) | Key Measured Numbers |
|---|---|---|---|
| **8 GiB** | [`custom/muse-glimmer-1.5-30b-llamacpp-8gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-8gib/) | — | `7.20 / 7.76 GiB` VRAM, **`10.4–9.31 tok/s`** (`0.5k–30k`), `1×32k`, `6/6` contract |
| **12 GiB** | [`custom/muse-glimmer-1.5-30b-llamacpp-12gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-12gib/) | — | `10.97 / 11.52 GiB` VRAM, **`15.5–14.4 tok/s`** (`0.5k–30k`), `2×32k`, `6/6` contract |
| **16 GiB** | [`custom/muse-glimmer-1.5-30b-llamacpp-16gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-16gib/) | — | `14.11 / 14.18 GiB` VRAM, **`35.2–28.2 tok/s`** (`0.5k–30k`), `2×32k`, `6/6` contract |
| **24 GiB** | [`vllm/muse-glimmer-1.5-30b-nvfp4-24gib`](../../vllm/muse-glimmer-1.5-30b-nvfp4-24gib/) | [`custom/muse-glimmer-1.5-30b-llamacpp-24gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-24gib/) | vLLM: **`221–168 tok/s`**, **`551 tok/s` C4**, `3.48 s` 30k TTFT (`22.4 GiB`) · llama.cpp: **`175–147 tok/s`**, vision ON, `8 s` warm start (`21.0 GiB`) |
| **32 GiB** | [`vllm/muse-glimmer-1.5-30b-nvfp4-32gib`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib/) | [`sglang/muse-glimmer-1.5-30b-nvfp4-32gib`](../../sglang/muse-glimmer-1.5-30b-nvfp4-32gib/) · [`custom/muse-glimmer-1.5-30b-llamacpp-32gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-32gib/) | vLLM: **`222–157 tok/s`** (`0.5k–60k`), **`790 tok/s` C8**, `307k` KV (`28.3 GiB`) · SGLang: **`467 tok/s` C8**, vision ON, `108 ms` C8 TTFT (`30.5 GiB`) · llama.cpp: full `F16` KV, vision ON, `8 s` start (`24.4 GiB`) |

## Master Matrix (All 9 Benchmarked Recipes)

| Recipe | Tier | Engine | Format / KV | Vision | Idle / Peak VRAM | Decode `0.5k / 8k / 30k / 60k` (tok/s) | 30k TTFT (s) | Concurrency Med Agg (tok/s) | Contract |
|---|---|---|---|---|---:|---|---:|---|---|
| [llamacpp-8gib](../../custom/muse-glimmer-1.5-30b-llamacpp-8gib/) | 8 GiB | `llama.cpp` | `Q4_K` + DFlash-2, `Q4_1`/F16 | Off | `7.20 / 7.76 GiB` | `10.4 / 9.84 / 9.31 / —` | `37.8` | `C1 12.3` *(peak 15.2)* | **6/6** |
| [llamacpp-12gib](../../custom/muse-glimmer-1.5-30b-llamacpp-12gib/) | 12 GiB | `llama.cpp` | `Q4_K` + DFlash-2, `Q4_1`/F16 | Off | `10.97 / 11.52 GiB` | `15.5 / 13.2 / 14.4 / —` | `27.6` | `C1 19.9` / `C2 15.4` | **6/6** |
| [llamacpp-16gib](../../custom/muse-glimmer-1.5-30b-llamacpp-16gib/) | 16 GiB | `llama.cpp` | `Q4_K` + DFlash-2, `Q4_1`/F16 | Off | `14.11 / 14.18 GiB` | `35.2 / 28.6 / 28.2 / —` | `16.1` | `C1 35.9` / `C2 35.3` | **6/6** |
| [llamacpp-24gib](../../custom/muse-glimmer-1.5-30b-llamacpp-24gib/) | 24 GiB | `llama.cpp` | `Q4_K` + DFlash-2, `Q4_1`/F16 | **On** | `21.01 / 21.05 GiB` | `175 / 153 / 147 / —` | `7.26` | `C1 173` / `C2 282` / `C4 196` | **6/6** |
| [sglang-24gib](../../sglang/muse-glimmer-1.5-30b-nvfp4-24gib/) | 24 GiB | `SGLang` | `NVFP4` + DFlash-2, `BF16` | Off | `22.25 / 23.38 GiB` | `170 / 156 / 150 / —` | `7.93` | `C1 176` / `C2 302` / `C4 393` | **6/6** |
| [vllm-24gib](../../vllm/muse-glimmer-1.5-30b-nvfp4-24gib/) | 24 GiB | `vLLM` | `NVFP4` + DFlash-2, `nvfp4_swa_fp8` | Off | `21.81 / 22.42 GiB` | **`221 / 182 / 168 / —`** | **`3.48`** | `C1 199` / `C2 351` / **`C4 551`** | 5/6 *(2.95× cache)* |
| [llamacpp-32gib](../../custom/muse-glimmer-1.5-30b-llamacpp-32gib/) | 32 GiB | `llama.cpp` | `Q4_K` + DFlash-2, full `F16` | **On** | `24.33 / 24.36 GiB` | `184 / 152 / 153 / —` | `7.26` | `C1 166` / `C2 272` / `C8 301` | **6/6** |
| [sglang-32gib](../../sglang/muse-glimmer-1.5-30b-nvfp4-32gib/) | 32 GiB | `SGLang` | `NVFP4` + DFlash-2, `BF16` | **On** | `29.64 / 30.45 GiB` | `175 / 148 / 148 / 127` | `7.85` | `C1 187` / `C2 301` / `C4 399` / `C8 467` | **6/6** |
| [vllm-32gib](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib/) | 32 GiB | `vLLM` | `NVFP4` + DFlash-2, `nvfp4_swa_fp8` | Off | `27.80 / 28.30 GiB` | **`222 / 174 / 151 / 157`** | **`3.48`** | `C1 200` / `C2 371` / `C4 537` / **`C8 790`** | **6/6** |

## 1. Scaling Across GPU VRAM Tiers (`llama.cpp`, 8–32 GiB)

Moving from partial CPU offload (`8 → 12 → 16 GiB`) to full GPU residency (`24 → 32 GiB`) yields a clean monotonic ladder (`10.4 → 15.5 → 35.2 → 175 → 184 tok/s` at `0.5k`), with flat decode across `0.5k–30k` thanks to Muse-Glimmer-1.5's hybrid `39 SWA-2048 / 13 global` architecture.

Full summary tables: [bench/llamacpp-tiers/summary.md](bench/llamacpp-tiers/summary.md) ([summary card](bench/llamacpp-tiers/summary/summary.html)) · Small-card breakdown (`8 / 12 / 16 GiB`): [bench/llamacpp-small-cards/summary.md](bench/llamacpp-small-cards/summary.md) ([summary card](bench/llamacpp-small-cards/summary/summary.html)).

![Shardio Labs summary: Muse-Glimmer-1.5-30B on llama.cpp (8-32 GiB)](bench/llamacpp-tiers/summary/summary-wide.png)

![Shardio Labs summary: Muse-Glimmer-1.5-30B small cards (8, 12, 16 GiB)](bench/llamacpp-small-cards/summary/summary-wide.png)

![llama.cpp decode across 8-32 GiB](bench/llamacpp-tiers/charts/context-decode_tps.png)
![llama.cpp prefill across 8-32 GiB](bench/llamacpp-tiers/charts/context-prompt_tps.png)
![llama.cpp peak memory across 8-32 GiB](bench/llamacpp-tiers/charts/context-memory_peak_gib.png)

### Why DFlash-2 Gives 2.0–2.7× Speedup on Small Partially-Offloaded Cards

A naive VRAM calculation on an 8–16 GiB card omits the `1.75 GiB` DFlash-2 drafter to squeeze 5–7 more target layers onto GPU. Matched standalone `llama-server` probes (`256` output tokens, same `Q4_K` checkpoint and host) prove the opposite — keeping the small drafter resident on GPU (`-ngld 999`) batches 16 verification tokens per CPU layer pass, amortizing host-RAM bandwidth across every speculative block:

| Tier | Plain Offload (no drafter) | With GPU-Resident DFlash-2 (`-ngld 999`) | DFlash-2 Speedup |
|---|---|---|---|
| **8 GiB** | `-ngl 20`, `1×32k` (`6.40 GiB`): `2.47 tok/s` | `-ngl 15`, `1×32k` (`7.38 GiB`): **`6.66 tok/s`** | **`2.70×`** |
| **12 GiB** | `-ngl 34`, `2×32k` (`10.17 GiB`): `4.21 tok/s` | `-ngl 28`, `2×32k` (`10.90 GiB`): **`9.20 tok/s`** | **`2.19×`** |
| **16 GiB** | `-ngl 45`, `2×32k` (`13.04 GiB`): `9.21 tok/s` | `-ngl 40`, `2×32k` (`14.04 GiB`): **`18.76 tok/s`** | **`2.04×`** |

*(Pinning `-t 24` to the 28-vCPU host quota in the final Keystone runs lifted these further to **`10.4 / 15.5 / 35.2 tok/s`** at 0.5k.)*

## 2. Three-Engine Head-to-Head at 24 GiB

Full summary table: [bench/24gib-engines/summary.md](bench/24gib-engines/summary.md) · Shareable card: [bench/24gib-engines/summary/summary.html](bench/24gib-engines/summary/summary.html).

![Shardio Labs summary: Muse-Glimmer-1.5-30B 24 GiB tier](bench/24gib-engines/summary/summary-wide.png)

![24 GiB decode comparison](bench/24gib-engines/charts/context-decode_tps.png)
![24 GiB concurrency comparison](bench/24gib-engines/charts/concurrency-aggregate_tps.png)

- **vLLM leads in raw speed** (`+26%` decode vs `llama.cpp` at 0.5k, **`2.1×` faster prefill**, **`551 tok/s` C4** = `+181%` vs `llama.cpp` and `+40%` vs SGLang) because it runs all `104` MLP layers on native SM120 FP4 Tensor Cores (`FlashInferCutlassNvFp4LinearKernel`) and compresses KV cache with `nvfp4_swa_fp8`.
- **SGLang leads in cached TTFT** (`54–77 ms` p50 across `C1–C4`, `245.8×` RadixAttention prefix-cache speedup) and scales cleanly to `393 tok/s` at `C4` with unquantized `BF16` KV cache.
- **`llama.cpp` is the only multimodal 24 GiB option**, uses the **lowest VRAM (`21.05 GiB` peak)**, boots in **`8 s` warm** (vs `62–136 s`), and keeps `C1–C2` speed (`173 / 282 tok/s`) remarkably close to NVFP4 engines.

## 3. Three-Engine Head-to-Head at 32 GiB

Full summary table: [bench/32gib-engines/summary.md](bench/32gib-engines/summary.md) · Shareable card: [bench/32gib-engines/summary/summary.html](bench/32gib-engines/summary/summary.html).

![Shardio Labs summary: Muse-Glimmer-1.5-30B 32 GiB tier](bench/32gib-engines/summary/summary-wide.png)

![32 GiB decode comparison](bench/32gib-engines/charts/context-decode_tps.png)
![32 GiB prefill comparison](bench/32gib-engines/charts/context-prompt_tps.png)
![32 GiB concurrency comparison](bench/32gib-engines/charts/concurrency-aggregate_tps.png)
![32 GiB concurrent TTFT comparison](bench/32gib-engines/charts/concurrency-ttft.png)

### Key Architectural Findings on RTX 5090 (SM120)

1. **Why vLLM is `2.25×` faster at prefill and `1.69×` faster at `C8` than SGLang on SM120:**
   vLLM dispatches all `104` `modelopt_fp4` MLP layers (`gate_up_proj`, `down_proj`, ~80% of FLOPs) to **`FlashInferCutlassNvFp4LinearKernel`** (native Blackwell FP4 Tensor Cores) and uses Marlin only for the `157` weight-only attention/head projections. SGLang PR `#59492` explicitly falls back to **`marlin` (`W4A16` dequant) across all FP4 linear layers on SM120**, capping prefill around `~4,000 tok/s` vs vLLM's `~9,550 tok/s`.
2. **Why SGLang is the best 32 GiB multimodal serving engine:**
   vLLM reserves a `76,800`-token video encoder warmup cache when multimodal is enabled and OOMs `31.84 GiB`, requiring `language_model_only: true`. SGLang loads the full ViT-G/14 vision encoder + DFlash-2 + `107,705` `BF16` KV tokens inside `30.45 GiB` peak VRAM, achieves the **lowest concurrent TTFT (`53–108 ms` p50 across `C1–C8`)**, and passes `6/6` contract checks.
3. **Why `llama.cpp` 32 GiB remains compelling for local & low-overhead deployments:**
   It fits full `Q4_K` + ViT-G/14 vision + DFlash-2 + **`8 × 32k` unquantized `F16` KV** in just **`24.36 GiB` peak VRAM**, starts in **`8 s`** (zero JIT/CUDA graph compile), and delivers `184–153 tok/s` single-stream decode (`301 tok/s` at `C8`).

## 4. Tool-Calling Hardening Across Engines

All nine benchmarked recipes passed the baseline single-call `get_weather` contract check, but multi-turn coding-agent workloads expose engine-specific Muse-Glimmer 1.5 parser defects (driven by the new `to=commentary` channel, consecutive-message parallel tool calls, and string-typed JSON payloads):

| Engine | Pinned Parser Issue | Recommended Hardening |
|---|---|---|
| **vLLM** (`1bd35fc70` + `#75696`) | Legacy `muse_glimmer` drops `to=commentary`, coerces `"type": "string"` JSON/numeric args (`_preserve_string_parameters = False`), can drop the first streamed parallel call across DFlash-2 deltas, and reports `reasoning_tokens: 0`. | Updated both vLLM recipes to vLLM's built-in unified `muse` parser (`reasoning_parser: muse`, `tool_call_parser: muse` in `vllm/parser/muse.py`), which fixes all four defects on `1bd35fc70`. |
| **`llama.cpp`** (`b4db4ebf8` + `#35154`) | `common/chat.cpp` routes 1.5 templates (`to=commentary`) to `muse-spark.cpp`, causing HTTP 500 `unparsed peg-native output` on multi-turn/parallel histories (`#35250`, `#35402`). | Cherry-pick commit `5e6424ef90` (PR `#35283`, unified token-aware `common/parsers/muse.cpp`) onto the pinned tree. If DFlash-2 rollback corruption appears (`#35393`), test `--spec-draft-n-max 6` or disable `--model-draft`. |
| **SGLang** (`fcc3f24381`, PR `#59492`) | `MuseGlimmerDetector` silently drops unregistered/doubled bare tool names (`read.read`), runs unconditional `json.loads()` on string parameters, and can swallow 0-arg calls into `reasoning_content` if `<\|eom\|>` is omitted. | Set `SGLANG_FORWARD_UNKNOWN_TOOLS=1` immediately (now in both SGLang Quickstarts); patch `muse_glimmer_detector.py` / `reasoning_parser.py` for schema-aware string preservation, head-prefix normalization, and header-terminated reasoning. |

**Sampling & verification:** Serve coding agents with Meta's recommended sampling (`temperature: 1.0`, `top_p: 0.95`, `top_k: 64`, `repetition_penalty: 1.0`; never `repetition_penalty > 1.0` because Muse copies drafted code verbatim from `to=self`) and verify real tool-calling behavior with `tools/chat-contract/verify_chat_contract.py --tool-probes`.

## Reproduction & Artifacts

- Per-tier raw `results.json`, `contract.json`, `data.csv`, `report.html`, and charts live under each recipe's `bench/` directory.
- Multi-series comparison bundles live under:
  - [bench/llamacpp-tiers/summary.md](bench/llamacpp-tiers/summary.md)
  - [bench/llamacpp-small-cards/summary.md](bench/llamacpp-small-cards/summary.md)
  - [bench/24gib-engines/summary.md](bench/24gib-engines/summary.md)
  - [bench/32gib-engines/summary.md](bench/32gib-engines/summary.md)
