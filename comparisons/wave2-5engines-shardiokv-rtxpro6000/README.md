# Wave 2: Five-Engine + Shardio KV Live Sweep & Qwen3.8-27B Fix Proof (RTX PRO 6000 Blackwell 96 GiB)

Head-to-head single-stream (`C1`) live GPU qualification of **five Wave 2 model families** (`Nemotron-3.5-Lightning-30B-A3B`, `Gemma-4-26B-A4B`, `Qwen3.6-35B-A3B`, `Inkling-2-Mini`, and `GPT-OSS-20B`) across **all five Keystone `v0.9.0` inference engines** (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`, and native `Magnitude`), plus live post-fix proof of the **`Qwen3.8-27B` vLLM + Shardio KV kernel-block-splitting fix** ([`shardiolabs/shardiokv#25`](https://github.com/shardiolabs/shardiokv/pull/25), commit `a693a21`). Measured on **2027-01-01–2027-01-02** across two single-GPU **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GiB`, SM120)** hosts.

## Test Stack & Methodology

| Component | Exact Version / Build |
| :--- | :--- |
| **Orchestrator** | Keystone `v0.9.0` (ADR 0060 decoupled cache + ADR 0059 A3 ZDR + ADR 0061 native Magnitude) |
| **External KV Cache** | Shardio KV `v0.9.1` daemon binary & stock unmodified `shardiokv_sglang` / `shardiokv proxy` / `ShardioTensorFoldBridge`; `shardiokv_vllm` tested with [`shardiolabs/shardiokv#25`](https://github.com/shardiolabs/shardiokv/pull/25) (`a693a21`, kernel-block splitting + detached Mamba/GDN checkpoints — post-`v0.9.1` `main`) |
| **vLLM** | Stock `vLLM 0.36.0`, clean venv |
| **SGLang** | Stock `SGLang 1.0.1`, clean venv |
| **llama.cpp** | `llama.cpp 1.2.0-dev` (commit `7b923e60a`, SM120 CUDA build) |
| **TensorFold** | Native `TensorFold 1.4.10` (`linux-x86_64`) |
| **Magnitude** | Native `magnitude-engine 0.1.0+1691bf50` with sibling `runtime/libnvrtc.so.12` + `libnvrtc-builtins.so.12.9` (native-only) |
| **Hardware** | Host A: 1× RTX PRO 6000 Blackwell WS `96 GiB` (`128 GiB` RAM, CUDA `13.0` toolkit — `Nemotron-3.5-Lightning` Batch A & `Qwen3.8-27B` fix proof). Host B: 1× RTX PRO 6000 Blackwell WS `96 GiB` (`1 TiB` RAM, `0 B` swap, driver `620.73.04`, CUDA `13.5` driver / `13.0` toolkit — `Gemma-4-26B-A4B`, `Qwen3.6-35B-A3B`, `Inkling-2-Mini`, `GPT-OSS-20B`, and `Nemotron-3.5-Lightning` `llama.cpp` proxy). |

Sanitized Keystone startup and weight receipts for all Keystone-managed deployments (excluding the five standalone `llama.cpp + shardiokv proxy` runs and the direct `Qwen3.8-27B` proof) are recorded in [`bench/keystone-startup-receipts.json`](bench/keystone-startup-receipts.json).

**Multi-tenant eviction & isolation protocol:** Each run sends cold single-stream prompts (`13.2k–19.3k` tokens depending on model tokenizer) containing unique passkey tokens for Tenant A (`T1`) and Tenant B (`T2`), followed by intervening evictor tenants (`T3_E*`) sized to evict earlier prefixes from bounded GPU KV memory, followed by warm returns for Tenant A (`T4`) and Tenant B (`T5`). On `vllm` and `llama.cpp` proxy arms, a cross-salt probe (`T6`: Tenant Z sends Tenant A's prompt under a different `cache_salt` or Bearer token) tests cross-tenant isolation. SGLang receipts omit `T6` (SGLang does not support per-request `cache_salt`).

---

## Executive Findings

1. **`Gemma-4-26B-A4B` NVFP4 on stock `SGLang 1.0.1` + Keystone `cache:` (`shardiokv v0.9.1`, HiCache enabled) delivers `6.63× / 7.82×` post-eviction TTFT recovery with a −0.4% mean decode delta:** With `--moe-runner-backend flashinfer_cutlass` and `2 GiB` FP8 KV (`6` tenants / `4` evictors, `15,624–16,083` prompt tokens), warm `T4 / T5` TTFT dropped from `0.7631 / 0.7630 s` (`14` cached tokens) to **`0.1151 / 0.0976 s`** (**`6.63× / 7.82×`**) with **`15,623 / 15,624`** (`99.99%`) tokens restored, **`8/8` passkey recall**, `-0.4%` mean decode delta (`146.22` → `145.57 tok/s`), and `-0.95%` cold TTFT delta. *(Evidence note: the committed receipt records `daemon_mem: null` and no separate L3 hit counter or connector trace, so it does not isolate Shardio KV L3 restores from SGLang HiCache's host RAM tier.)* Shipped today as a Keystone `schema_version: 2` bundle ([`sglang/gemma-4-26b-a4b-nvfp4-shardiokv-32gib`](../../sglang/gemma-4-26b-a4b-nvfp4-shardiokv-32gib/)).
2. **`shardiokv#25` (`a693a21`) resolves the Wave 1 hybrid GDN/Mamba vLLM corruption and proves `6.05×–22.22×` recovery across `Qwen3.8-27B` and `Nemotron-3.5-Lightning`:** Root cause was vLLM `0.36.0` kernel-block splitting (`kernel_block_size=64 < block_size`, e.g. `ratio=25` on `Qwen3.8-27B` FP8 and `ratio=33` on `Nemotron-3.5-Lightning` FP8) plus detached Mamba/GDN prefill checkpoints exported outside `req.group_block_ids`. With `a693a21` applied:
   - **`Qwen3.8-27B` NVFP4 (`vLLM 0.36.0`, `1.7 GiB` FP8 KV, `12,526–13,107` prompts, direct proof):** Warm `T4 / T5` TTFT dropped from `2.5635 / 2.6330 s` to **`0.4239 / 0.1185 s`** (**`6.05× / 22.22×`**) in Standard mode and **`0.4265 / 0.1226 s`** (**`6.01× / 21.48×`**) in ZDR (`memory-only`) mode, with **`9/9` verbatim passkey recall** on every arm and `0` cross-salt hits (`T6 = 2.6344 / 2.6548 s`).
   - **`Nemotron-3.5-Lightning-30B-A3B` NVFP4 (`vLLM 0.36.0`, `1 GiB` FP8 KV, `18.7k` prompts, through Keystone `v0.9.0`):** Warm `T4 / T5` TTFT dropped from `1.4604 / 1.4624 s` (`0` cached) to **`0.1955 / 0.2007 s`** (**`7.47× / 7.29×`**) with **`16,896 / 18,744`** tokens restored, **`10/10` passkey recall**, `0` cross-salt leakage, and `190.5–228.0 tok/s` decode.
   - **`Qwen3.6-35B-A3B` NVFP4 (`vLLM 0.36.0`, `1536 MiB` FP8 KV):** Passed **`9/9` verbatim passkey recall** with `14,784 / 14,806` cached tokens and `0` cross-salt leakage (note: `1536 MiB` FP8 KV held all 6 tenants in GPU VRAM on baseline too, so L3 eviction was not exercised on Qwen3.6).
   - *Release gating:* Because `a693a21` merged on `shardiokv` `main` after `v0.9.1` was tagged, **no `v0.9.1`-pinned vLLM Shardio KV bundles are shipped for split-block models in this PR**; those bundles wait for `shardiokv v0.9.2`.
3. **Native `Magnitude` (`engine: magnitude`, ADR 0061) qualified on 4 of 5 Wave 2 models and sets the decode lead on `Gemma-4-26B-A4B`:**
   - **`Gemma-4-26B-A4B` (`Q4_0` QAT):** **`258.7–261.4 tok/s`** (`260.17` mean, **`7/7` passkey**, `17,282 MiB` VRAM) — **fastest decode of the 4 engines that ran** (TensorFold unsupported; `1.59×` mean vs vLLM NVFP4 `163.94`, `1.78×` vs SGLang NVFP4 `146.22`, and `1.35×` vs llama.cpp steady mean `192.49 tok/s` / `1.32×` vs peak `197.7 tok/s`).
   - **`Qwen3.6-35B-A3B` (`UD-Q4_K_XL`):** **`270.6–277.2 tok/s`** (`275.44` mean, **`7/7` passkey**, `25,252 MiB` VRAM) — `+35%` faster decode than steady `llama.cpp` (`196.4–210.2 tok/s`), matching vLLM NVFP4 (`275.2–283.9`) and trailing only TensorFold MLX-4bit-MTP (`282.6–321.4`).
   - **`Inkling-2-Mini` (`UD-Q4_K_XL`):** **`7/7` passkey**, **`1.5821 / 1.5896 s`** prefill (`2.1×` faster prefill than llama.cpp's `3.3681 / 3.3547 s`), `95.5–96.7 tok/s` decode (`23,514 MiB` VRAM).
   - **`Nemotron-3.5-Lightning-30B-A3B` (`Q4_0`):** `206.8–210.8 tok/s` (`208.93` mean, `2.10–2.14 s` prefill, faster than Host-A llama.cpp's `183.1–186.2 tok/s` / `3.53 s`), `4/7` passkey because `TENANT-A` hit `max_tokens=512` mid-thinking after emitting `ALPHA` (`TENANT-B`/`E1`/`E2` passed `4/4`).
   - **`GPT-OSS-20B`:** Unsupported (`magnitude-engine: no registered model family recognizes architecture "gpt-oss"`).
4. **Live engineering & security catches from Wave 2 (tracked for `shardiokv v0.9.2`):**
   - **Piecewise CUDA-graph decode penalty on vLLM `0.36.0`:** `ShardioKVConnector.requires_piecewise_for_cudagraph() -> True` overrides `cudagraph_mode` from `FULL_AND_PIECEWISE` to `PIECEWISE`, cutting single-stream decode throughput on `Qwen3.6-35B-A3B` (`279.5 → 105.7 tok/s`), `Inkling-2-Mini` (`170.0 → 56.7 tok/s`), and `GPT-OSS-20B` (`275.5 → 148.1 tok/s`).
   - **`Gemma-4-26B-A4B` vLLM + Shardio KV startup error:** `transformers` `5.27` raises `AmbiguousGlobalPerLayerAttributeError` when `ShardioKVConnector` reads `config.num_key_value_heads` globally on heterogeneous SWA/full-attention configs.
   - **`GPT-OSS-20B` vLLM + Shardio KV (`0` cached tokens):** Alternating sliding-window (`128`) + full-attention blocks reported `0` restored prefix tokens on `T4`/`T5` (`9/9` passkey, safe fallback).
   - **`llama-server` backend prefix reuse on `T6` (inferred `--cache-ram` interaction):** Across all five `llama.cpp + shardiokv proxy` runs, `T6` returned **`X-Shardio-Cache: MISS`** at the proxy while `llama-server` still reported `13,220–18,740` cached tokens (`T6` TTFT `0.22–0.72 s`). Because the receipts record `T6` with `tenant: "TENANT-A"` and do not store distinct anonymized credential identities, backend launch flags, or a `--cache-ram 0` control run, the inferred cause is `llama-server` v1.2.0's default unsalted internal `--cache-ram` matching the prior prompt after a proxy miss; as a proposed mitigation, multi-tenant `llama-server` deployments behind `shardiokv proxy` should pass `--cache-ram 0` and verify cross-tenant isolation directly.
   - **`SGLang 1.0.1` kernel-build stalls on `Inkling-2-Mini`, `GPT-OSS-20B`, and `Qwen3.6-35B-A3B`:** All three hit Keystone's `600 s` `kernel_build_stalled` guard (`timeouts.kernel_build_no_progress`) during FlashInfer/Triton JIT on SM120 / CUDA `13.5` driver without producing stdout or compiler CPU progress.

---

## Model 1 — `Nemotron-3.5-Lightning-30B-A3B` (23 Mamba-2 + 6 Attention Hybrid MoE)

Prompts: `18,744–19,307` tokens across all engines (`7` tenants / `5` evictors on vLLM & SGLang, `4` tenants / `2` evictors on llama.cpp, TensorFold baseline & Magnitude, and `2` tenants + `T6` across a cold restart with `0` evictors on TensorFold bridge). All arms except `llama.cpp + shardiokv proxy` ran on **Host A** (`128 GiB` RAM); `llama.cpp + shardiokv proxy` ran on **Host B** (`1 TiB` RAM, faster CPU/PCIe — see note below).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`1 GiB` FP8 KV) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (`bee75962`) | `10/10` | `1.4832 s` | `1.4604 / 1.4624 s` | `0 / 0` | `1.4630 s` (`0`) | `205.7–210.4` | `22,732 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/vllm-baseline.json) |
| **`vLLM 0.36.0` + Shardio KV (`fp8`, `a693a21`)** | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (`bee75962`) | **`10/10`** | `1.5131 s` | **`0.1955 / 0.2007 s`** (`7.47× / 7.29×`) | **`16,896 / 16,896`** | `1.4877 s` (`0`) | `190.5–228.0` | `22,788 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/vllm-shardiokv-fp8.json) |
| `SGLang 1.0.1` Baseline (`1 GiB` FP8 KV) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (`bee75962`) | `9/9` | `2.0594 s` | `0.0447 / 0.0416 s` *(VRAM)* | `18,688 / 18,688` | — | **`265.0–286.3`** | `33,128 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/sglang-baseline.json) |
| `SGLang 1.0.1` + Shardio KV (`fp8`, *L3 unexercised*) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (`bee75962`) | `9/9` | `2.0414 s` | `0.0450 / 0.0418 s` *(VRAM)* | `18,688 / 18,688` | — | `261.5–285.1` | `33,168 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/sglang-shardiokv-fp8.json) |
| `llama.cpp 1.2.0-dev` Baseline *(Host A)* | `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` `Q4_0` (`75d8aba6`) | `6/6` | `5.0671 s` | `3.5261 / 3.5505 s` | `5 / 5` | — | `183.1–186.2` | `18,602 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/llamacpp-baseline.json) |
| `llama.cpp 1.2.0-dev` + `shardiokv proxy` *(Host B)* | `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` `Q4_0` (`75d8aba6`) | **`7/7`** | `3.9689 s` | **`1.6897 / 1.0443 s`** (`1.49× / 2.41×` vs own steady cold `2.51 s`) | **`18,740 / 18,741`** | `0.2221 s` (`MISS` proxy; `18,740` backend cached) | `226.0–271.1` | `18,602 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/llamacpp-shardiokv-proxy.json) |
| `TensorFold 1.4.10` Baseline | `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` (`d9d758fb`) | `4/6` *(T1/T4 trunc)* | `1.7967 s` | `0.0402 / 0.0401 s` *(VRAM)* | `18,738 / 18,739` | — | `237.4–240.2` | `18,784 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/tensorfold-baseline.json) |
| `TensorFold 1.4.10` + `ShardioTensorFoldBridge` | `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` (`d9d758fb`) | `2/5` *(A trunc)* | `1.7925 s` *(T1–T2)* | `1.7785 / 1.8116 s` *(196.6 MB round-trip, `0` hit)* | `0 / 0` | `1.8167 s` (`0`) | `234.2–236.7` | `18,784 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/tensorfold-shardiokv.json) |
| **`Magnitude 0.1.0`** *(native-only)* | `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` `Q4_0` (`75d8aba6`) | `4/7` *(A trunc @ 512)* | `2.1231 s` | `2.1253 / 2.1261 s` | `0 / 0` | `2.1298 s` (`0`) | `206.8–210.8` | `20,200 MiB` | [json](bench/nemotron-3.5-lightning-30b-a3b/magnitude-native.json) |

*Notes:*
- On `vLLM`, `16,896 / 18,744` cached tokens (`8 × 2,112`-token blocks) relied on `shardiokv#25` (`a693a21`, `kernel_block_size=64`, `ratio=33`); the vLLM `schema_version: 2` bundle is held until `shardiokv v0.9.2` is tagged.
- On `SGLang`, Nemotron's 6 attention layers fit all `7` tenants inside `1 GiB` FP8 VRAM (`cached_tokens = 18,688` on baseline `T4`/`T5`), so HiCache L3 was not exercised and no TTFT speedup was measured.
- On `llama.cpp + shardiokv proxy` (Host B), steady cold turns (`T2`/`T3_E1`/`T3_E2`) averaged `2.5148 s` (versus Host A's `3.53 s` baseline) and decode reached `265–271 tok/s` (versus Host A's `183–186 tok/s`); comparing proxy `T4`/`T5` against its own same-host steady cold turns gives `1.49× / 2.41×` (daemon RSS `1.02 GiB`, `1,065,744 KiB`).
- On `TensorFold + ShardioTensorFoldBridge`, the bridge synced `7` files (`4` `.st` cache files + `3` metadata files: `used`, `clock`, `written`; `196,625,120` bytes = `187.5 MiB`) to RAM in `0.2344 s`, wiped disk + cold-restarted TensorFold, hydrated all `7` files back in `0.3175 s`, and purged `198` chunks (`207,618,048` bytes), but TensorFold `1.4.10` reported `cached_tokens = 0` on post-restart hybrid Mamba turns.
- On `TensorFold` and `Magnitude`, thinking stayed active (`max_tokens=512`), so `TENANT-A` spent `~510` tokens reasoning and truncated right after emitting `ALPHA` (`ALPHA-7391-ZETA`), while `TENANT-B`/`E1`/`E2` completed cleanly (`373–499` tokens, `100%` passkey).

**Shipped Wave 2 recipe:** [`magnitude/nemotron-3.5-lightning-30b-a3b-q4-24gib`](../../magnitude/nemotron-3.5-lightning-30b-a3b-q4-24gib/).

---

## Model 2 — `Gemma-4-26B-A4B` (Heterogeneous SWA-256 + Full-512 MoE)

Prompts: `15,623–16,085` tokens across all engines (`6` tenants / `4` evictors on vLLM & SGLang, `4` tenants / `2` evictors on llama.cpp & Magnitude; all runs on Host B).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`2 GiB` BF16 KV) | `nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`) | `9/9` | `1.2297 s` | `0.5714 / 0.5718 s` | `0 / 0` | `0.5724 s` (`0`) | `149.1–168.7` | `21,838 MiB` | [json](bench/gemma-4-26b-a4b/vllm-baseline.json) |
| `vLLM 0.36.0` + Shardio KV (`fp8`) | `nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`) | *Blocked* | — | — | — | — | — | — | *(startup error: `AmbiguousGlobalPerLayerAttributeError`)* |
| `SGLang 1.0.1` Baseline (`2 GiB` FP8 KV, `flashinfer_cutlass`) | `nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`) | `8/8` | `0.9673 s` | `0.7631 / 0.7630 s` | `14 / 14` | — | `144.6–150.2` | `28,672 MiB` | [json](bench/gemma-4-26b-a4b/sglang-baseline.json) |
| **`SGLang 1.0.1` + Shardio KV `v0.9.1` (`cache: on`, HiCache)** | `nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`) | **`8/8`** | `0.9581 s` | **`0.1151 / 0.0976 s`** (**`6.63× / 7.82×`**) | **`15,623 / 15,624`** | — | `130.9–155.3` | `28,350 MiB` | [json](bench/gemma-4-26b-a4b/sglang-shardiokv-fp8.json) |
| `llama.cpp 1.2.0-dev` Baseline | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (`d1c082be`) | `6/6` | `2.8978 s` | `1.5115 / 1.5244 s` | `1 / 1` | — | `26.7–197.7` *(189.7–197.7 steady)* | `15,024 MiB` | [json](bench/gemma-4-26b-a4b/llamacpp-baseline.json) |
| `llama.cpp 1.2.0-dev` + `shardiokv proxy` | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (`d1c082be`) | **`7/7`** | `3.4615 s` | `3.2101 / 2.0374 s` (`0.47× / 0.75×`) | `15,618 / 15,619` | `0.4171 s` (`MISS` proxy; `15,618` backend cached) | `142.1–203.5` | `15,026 MiB` | [json](bench/gemma-4-26b-a4b/llamacpp-shardiokv-proxy.json) |
| **`Magnitude 0.1.0`** *(native-only)* | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (`d1c082be`) | **`7/7`** | `1.3696 s` | `1.4064 / 1.3607 s` | `0 / 0` | `1.3651 s` (`0`) | **`258.7–261.4`** (`260.17` mean) | `17,282 MiB` | [json](bench/gemma-4-26b-a4b/magnitude-native.json) |
| `TensorFold 1.4.10` | `nvidia/Gemma-4-26B-A4B-NVFP4` | *Unsupported* | — | — | — | — | — | — | — |

*Notes:* SGLang `1.0.1` required `--moe-runner-backend flashinfer_cutlass` because 2 of 128 experts carry distinct `w1`/`w3` global scales. On `vLLM 0.36.0 + Shardio KV`, `ShardioKVConnector.__init__` triggered `transformers.integrations.heterogeneity.configuration_utils.AmbiguousGlobalPerLayerAttributeError` on `config.num_key_value_heads`. On `llama.cpp + shardiokv proxy` (daemon RSS `1.93 GiB`, `2,025,436 KiB`), restoring the slot file was slower than Gemma-4's `1.52 s` cold prefill (`0.47× / 0.75×`).

**Shipped Wave 2 recipes:** [`sglang/gemma-4-26b-a4b-nvfp4-shardiokv-32gib`](../../sglang/gemma-4-26b-a4b-nvfp4-shardiokv-32gib/) · [`magnitude/gemma-4-26b-a4b-qat-q4-24gib`](../../magnitude/gemma-4-26b-a4b-qat-q4-24gib/).

---

## Model 3 — `Qwen3.6-35B-A3B` (30 GDN + 10 Attention Hybrid MoE)

Prompts: `14,804–15,265` tokens across all engines (`6` tenants / `4` evictors on vLLM, `4` tenants / `2` evictors on llama.cpp, TensorFold baseline & Magnitude, and `2` tenants + `T6` across a cold restart with `0` evictors on TensorFold bridge; all runs on Host B).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`1536 MiB` FP8 KV) | `nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`) | `9/9` | `0.6611 s` | `0.4587 / 0.1565 s` *(VRAM)* | `14,784 / 14,784` | `0.4745 s` (`0`) | `275.2–283.9` | `24,454 MiB` | [json](bench/qwen3.6-35b-a3b/vllm-baseline.json) |
| `vLLM 0.36.0` + Shardio KV (`passthrough`, `a693a21`, *L3 unexercised*) | `nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`) | **`9/9`** | `0.5257 s` | `0.3227 / 0.1822 s` *(VRAM)* | `14,784 / 14,784` | `0.5187 s` (`0`) | `95.4–111.5` | `24,506 MiB` | [json](bench/qwen3.6-35b-a3b/vllm-shardiokv.json) |
| `SGLang 1.0.1` Baseline (`1536 MiB` FP8 KV) | `nvidia/Qwen3.6-35B-A3B-NVFP4` (`1355db6a`) | *Stalled* | — | — | — | — | — | — | *(600 s `kernel_build_stalled`)* |
| `llama.cpp 1.2.0-dev` Baseline | `unsloth/Qwen3.6-35B-A3B-GGUF` `UD-Q4_K_XL` (`a483e9e6`) | `6/6` | `1.4176 s` | `1.3432 / 1.3565 s` | `0 / 0` | — | `26.4–210.2` *(196.4–210.2 steady)* | `21,914 MiB` | [json](bench/qwen3.6-35b-a3b/llamacpp-baseline.json) |
| `llama.cpp 1.2.0-dev` + `shardiokv proxy` | `unsloth/Qwen3.6-35B-A3B-GGUF` `UD-Q4_K_XL` (`a483e9e6`) | **`7/7`** | `3.3129 s` | `2.1387 / 1.2433 s` (`0.63× / 1.09×`) | `14,802 / 14,804` | `0.2378 s` (`MISS` proxy; `14,802` backend cached) | `139.6–209.7` | `21,914 MiB` | [json](bench/qwen3.6-35b-a3b/llamacpp-shardiokv-proxy.json) |
| **`TensorFold 1.4.10`** Baseline (`MLX-4bit-MTP`) | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` (`f84b054c`) | **`6/6`** | `0.6674 s` | `0.1273 / 0.1275 s` *(VRAM)* | `12,288 / 12,288` | — | **`282.6–321.4`** | `24,744 MiB` | [json](bench/qwen3.6-35b-a3b/tensorfold-baseline.json) |
| `TensorFold 1.4.10` + `ShardioTensorFoldBridge` | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` (`f84b054c`) | `5/5` | `0.6715 s` *(T1–T2)* | `0.6539 / 0.6525 s` *(16 B meta only)* | `0 / 0` | `0.6327 s` (`0`) | `280.8–296.6` | `24,744 MiB` | [json](bench/qwen3.6-35b-a3b/tensorfold-shardiokv.json) |
| **`Magnitude 0.1.0`** *(native-only)* | `unsloth/Qwen3.6-35B-A3B-GGUF` `UD-Q4_K_XL` (`a483e9e6`) | **`7/7`** | `1.4801 s` | `1.3827 / 1.3721 s` | `0 / 0` | `1.3807 s` (`0`) | **`270.6–277.2`** (`275.44` mean) | `25,252 MiB` | [json](bench/qwen3.6-35b-a3b/magnitude-native.json) |

*Notes:* On `vLLM 0.36.0`, `1536 MiB` FP8 KV held all 6 tenants in GPU VRAM on baseline (`T4`/`T5` `cached_tokens = 14,784`), so L3 eviction was not exercised; the run confirmed `shardiokv#25` (`a693a21`) clean `9/9` passkey fidelity on a second GDN hybrid architecture and exposed the `requires_piecewise_for_cudagraph()` decode drop (`275.2–283.9 → 95.4–111.5 tok/s`). On `llama.cpp + shardiokv proxy`, daemon RSS was `1.39 GiB` (`1,455,056 KiB`).

**Shipped Wave 2 recipe:** [`magnitude/qwen3.6-35b-a3b-q4kxl-32gib`](../../magnitude/qwen3.6-35b-a3b-q4kxl-32gib/).

---

## Model 4 — `Inkling-2-Mini`

Prompts: `15,357–15,816` tokens across all engines (`6` tenants / `4` evictors on vLLM, `4` tenants / `2` evictors on llama.cpp & Magnitude; all runs on Host B).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`16 GiB` BF16 KV) | `thinkingmachines/Inkling-2-Mini` (`ed40e7da`) | `0/9` *(trunc @ 64)* | `6.3793 s` *(incl. `29.3 s` T1 JIT)* | `0.8076 / 0.8193 s` | `0 / 0` | `0.8002 s` (`0`) | **`168.7–170.5`** | `38,264 MiB` | [json](bench/inkling-2-mini/vllm-baseline.json) |
| `vLLM 0.36.0` + Shardio KV (`fp8`, `32 GiB` pool, `a693a21`) | `thinkingmachines/Inkling-2-Mini` (`ed40e7da`) | `0/9` *(trunc @ 64)* | `1.3642 s` | `9.9708 /` **`0.2932 s`** (`0.08× / 2.79×`) | **`15,104 / 15,104`** | `1.4510 s` (`0`) | `55.3–57.8` | `38,548 MiB` | [json](bench/inkling-2-mini/vllm-shardiokv-fp8.json) |
| `SGLang 1.0.1` Baseline (`16 GiB` BF16 KV, `--page-size 128`) | `thinkingmachines/Inkling-2-Mini` (`ed40e7da`) | *Stalled* | — | — | — | — | — | — | *(600 s `kernel_build_stalled`)* |
| `llama.cpp 1.2.0-dev` Baseline (`max_tokens=64`) | `unsloth/Inkling-2-Mini-GGUF` `UD-Q4_K_XL` (`8078d149`) | `0/6` *(trunc @ 64)* | `3.4565 s` | `3.3681 / 3.3547 s` | `12 / 12` | — | `136.6–138.6` | `17,790 MiB` | [json](bench/inkling-2-mini/llamacpp-baseline.json) |
| `llama.cpp 1.2.0-dev` + `shardiokv proxy` (`max_tokens=512`) | `unsloth/Inkling-2-Mini-GGUF` `UD-Q4_K_XL` (`8078d149`) | `4/7` *(3 trunc @ 512)* | `4.9562 s` | `3.2890 /` **`2.0302 s`** (`1.02× / 1.65×`) | **`15,353 / 15,353`** | `0.7243 s` (`MISS` proxy; `15,353` backend cached) | `137.5–139.5` | `17,790 MiB` | [json](bench/inkling-2-mini/llamacpp-shardiokv-proxy.json) |
| **`Magnitude 0.1.0`** *(native-only, `max_tokens=1024`)* | `unsloth/Inkling-2-Mini-GGUF` `UD-Q4_K_XL` (`8078d149`) | **`7/7`** | **`1.6158 s`** | `1.5821 / 1.5896 s` | `0 / 0` | `1.5742 s` (`0`) | `95.5–96.7` | `23,514 MiB` | [json](bench/inkling-2-mini/magnitude-native.json) |

*Notes:*
- `Inkling-2-Mini` requires `15.31 GiB` KV cache for a single `20,480`-token context on vLLM (`kv_cache: 16GiB`), so multi-tenant eviction occurs immediately. Shardio KV restored `15,104 / 15,359` tokens (`98.3%`) on both `T4` and `T5`, with `T4` incurring a `9.9708 s` first-hit compile before `T5` dropped to **`0.2932 s` (`2.79×`)** and `T6` stayed isolated (`0` cached). Decode dropped from `168.7–170.5` to `55.3–57.8 tok/s` due to `requires_piecewise_for_cudagraph()`.
- `Inkling-2-Mini` ignored `chat_template_kwargs.enable_thinking: false` and required `~330–491` reasoning+answer tokens; runs capped at `max_tokens=64` (`vLLM` arms & `llama.cpp` baseline) exhausted the token budget inside reasoning (`0/9`, `0/6`), while `Magnitude` (`max_tokens=1024`) passed **`7/7` (`100%`)** with `2.1×` faster prefill than `llama.cpp`. On `llama.cpp + shardiokv proxy`, daemon RSS was `2.14 GiB` (`2,242,620 KiB`).

**Shipped Wave 2 recipe:** [`magnitude/inkling-2-mini-q4kxl-32gib`](../../magnitude/inkling-2-mini-q4kxl-32gib/).

---

## Model 5 — `GPT-OSS-20B` (Alternating SWA-128 + Full Attention MXFP4 MoE)

Prompts: `13,225–13,684` tokens across all engines (`6` tenants / `4` evictors on vLLM, `4` tenants / `2` evictors on llama.cpp; all runs on Host B).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`1 GiB` BF16 KV) | `openai/gpt-oss-20b` (`6cee5e81`) | `9/9` | `0.4717 s` | `0.4585 / 0.4631 s` | `0 / 0` | `0.4599 s` (`0`) | `272.0–280.2` | `18,446 MiB` | [json](bench/gpt-oss-20b/vllm-baseline.json) |
| `vLLM 0.36.0` + Shardio KV (`fp8`, *0 L3 hits*) | `openai/gpt-oss-20b` (`6cee5e81`) | `9/9` | `0.5247 s` | `0.5284 / 0.5246 s` (`0.87× / 0.88×`) | `0 / 0` | `0.5236 s` (`0`) | `136.1–163.2` | `18,722 MiB` | [json](bench/gpt-oss-20b/vllm-shardiokv-fp8.json) |
| `SGLang 1.0.1` Baseline (`1 GiB` BF16 KV) | `openai/gpt-oss-20b` (`6cee5e81`) | *Stalled* | — | — | — | — | — | — | *(600 s `kernel_build_stalled`)* |
| **`llama.cpp 1.2.0-dev`** Baseline | `ggml-org/gpt-oss-20b-GGUF` `MXFP4` (`41e8a94d`) | **`6/6`** | `0.8339 s` | `0.8117 / 0.8141 s` | `60 / 60` | — | **`300.2–310.8`** | `12,016 MiB` | [json](bench/gpt-oss-20b/llamacpp-baseline.json) |
| `llama.cpp 1.2.0-dev` + `shardiokv proxy` | `ggml-org/gpt-oss-20b-GGUF` `MXFP4` (`41e8a94d`) | **`7/7`** | `2.2158 s` | `1.1013 /` **`0.6611 s`** (`0.74× / 1.23×`) | **`13,220 / 13,222`** | `0.3231 s` (`MISS` proxy; `13,220` backend cached) | **`304.5–315.1`** | `12,018 MiB` | [json](bench/gpt-oss-20b/llamacpp-shardiokv-proxy.json) |
| `Magnitude 0.1.0` | `ggml-org/gpt-oss-20b-GGUF` `MXFP4` (`41e8a94d`) | *Unsupported* | — | — | — | — | — | — | *(unrecognized architecture `gpt-oss`)* |

*Notes:* No new Wave 2 bundle is shipped for `GPT-OSS-20B`: `llama.cpp` remains the fastest single-stream engine (`300.2–315.1 tok/s`, existing `llamacpp/gpt-oss-20b-mxfp4-*` recipes), `shardiokv proxy` recovered `T5` (`1.23×`, `0.8141 → 0.6611 s`, daemon RSS `737 MiB` / `755,068 KiB`) while `T4` took `1.1013 s` (`0.74×`), `vLLM + Shardio KV` recorded `0` L3 hits on alternating SWA-128 + full-attention blocks, and `Magnitude 0.1.0` does not recognize the `gpt-oss` architecture yet.

---

## Addendum — Live Proof of the `Qwen3.8-27B` vLLM + Shardio KV Fix (`shardiolabs/shardiokv#25`)

In Wave 1, `Qwen3.8-27B` NVFP4 (`48` GDN + `16` attention layers) was held back because `ShardioKVConnector` `v0.9.1` corrupted warm-restored outputs (`0/2` passkey on `T4`/`T5`). [`shardiolabs/shardiokv#25`](https://github.com/shardiolabs/shardiokv/pull/25) (merged at `a693a21`) fixed both root causes: (1) vLLM `0.36.0` kernel-block splitting (`block_size=1600`, `kernel_block_size=64`, `ratio=25`) where `slot_bytes` and block indexing previously covered only 1 of 25 kernel blocks per manager block, and (2) detached Mamba/GDN prefill checkpoints exported outside `req.group_block_ids`.

Direct live verification on **Host A** (`vLLM 0.36.0`, `nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, `kv_cache_dtype=fp8`, `kv_cache_memory_bytes=1,825,361,100` = `1.70 GiB`, `6` tenants / `4` evictors, `12,526–13,107`-token prompts, `50–51`-token completions, `local_chunks=0` verified on return turns):

| Arm (`vLLM 0.36.0`, `1.70 GiB` FP8 KV) | Passkey (`ref_ok`) | T1 / T2 Cold TTFT | T4 / T5 Warm Return TTFT | T6 Cross-Salt TTFT | Decode (tok/s) | Receipt |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Baseline (no Shardio KV) | `9/9` | `2.4822 / 2.5919 s` | `2.5635 / 2.6330 s` | `2.5750 s` | `39.2–40.2` (`39.62` mean) | [json](bench/qwen3.8-27b-fix/qwen38_vllm_fp8_evict_receipt.json) |
| **Shardio KV Standard (`passthrough`, `a693a21`)** | **`9/9`** | `2.5594 / 2.6652 s` | **`0.4239 / 0.1185 s`** (**`6.05× / 22.22×`**) | `2.6344 s` | `38.5–39.5` (`39.00` mean) | [json](bench/qwen3.8-27b-fix/qwen38_vllm_fp8_evict_receipt.json) |
| **Shardio KV ZDR (`memory-only`, `a693a21`)** | **`9/9`** | `2.5851 / 2.6902 s` | **`0.4265 / 0.1226 s`** (**`6.01× / 21.48×`**) | `2.6548 s` | `38.3–39.1` (`38.61` mean) | [json](bench/qwen3.8-27b-fix/qwen38_vllm_fp8_evict_receipt.json) |

*Note:* This direct verification launched `vLLM 0.36.0` + `shardiokv serve` directly rather than through Keystone `v0.9.0`; a `schema_version: 2` Keystone bundle for `Qwen3.8-27B` will be published once `shardiokv v0.9.2` ships `a693a21`.
