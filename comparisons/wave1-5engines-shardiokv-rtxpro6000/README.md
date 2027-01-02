# Wave 1: Five-Engine + Shardio KV v0.9.1 Live Sweep (RTX PRO 6000 Blackwell 96 GiB)

Head-to-head single-stream (`C1`) live GPU qualification of **four flagship model families** across **all five Keystone `v0.9.0` inference engines**: `vLLM`, `SGLang`, `llama.cpp`, and `TensorFold` (each evaluated natively and with **Shardio KV `v0.9.1`** where supported), plus native **`Magnitude`** (ADR 0061, native-only — no Shardio KV integration yet). Measured on **2027-01-01** on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GiB`, `97,887 MiB`, SM120, driver `620.73.04`, CUDA `13.5` driver / `13.0` toolkit, 1 TiB RAM)**.

## Test Stack & Methodology

| Component | Exact Version / Build |
| :--- | :--- |
| **Orchestrator** | Keystone `v0.9.0` (ADR 0060 decoupled cache + ADR 0059 A3 ZDR + ADR 0061 native Magnitude) |
| **External KV Cache** | Shardio KV `v0.9.1` (`shardiokv-0-9-1`, `8 GiB` host RAM pool, sealed `connector/` injected via Keystone `PYTHONPATH` for `vllm`/`sglang`; `shardiokv proxy --engine llamacpp`; `shardiokv_tensorfold.ShardioTensorFoldBridge`) |
| **vLLM** | Stock `vLLM 0.36.0` (Muse-Glimmer, Qwen3.8, Cascade-3) and stock `vLLM 0.35.0` (Qwen4 + Qwen3.8 retest), clean venvs |
| **SGLang** | Stock `SGLang 1.0.1`, clean venv |
| **llama.cpp** | `llama.cpp 1.2.0-dev` (commit `7b923e60a`, SM120 CUDA build) |
| **TensorFold** | Native `TensorFold 1.4.10` (`linux-x86_64`) |
| **Magnitude** | Native `magnitude-engine 0.1.0+1691bf50` with sibling `runtime/libnvrtc.so.12` + `libnvrtc-builtins.so.12.9` (native-only) |

Sanitized Keystone startup and weight receipts for all deployments are recorded in [`bench/keystone-startup-receipts.json`](bench/keystone-startup-receipts.json).

**Multi-tenant eviction & isolation protocol:** Each run sends cold `12k–15.7k`-token single-stream prompts containing unique passkey tokens for Tenant A (`T1`) and Tenant B (`T2`), followed by intervening evictor tenants (`T3*`) sized to evict earlier prefixes from bounded GPU KV memory, followed by warm returns for Tenant A (`T4`) and Tenant B (`T5`). On `vllm` and `llama.cpp` proxy arms, a cross-salt probe (`T6`: Tenant D sends Tenant A's prompt under a different `cache_salt` or Bearer token) verifies isolation (`0` cached tokens on `vllm`; `X-Shardio-Cache: MISS` at the proxy layer on `llama.cpp`, while `llama-server`'s own slot still matched the shared system-prompt prefix of `145` / `13` / `6` tokens identical to baseline). SGLang receipts omit `T6` (SGLang does not support per-request `cache_salt`), and on `vllm` ZDR (`retention: zero`), two unsalted requests (streaming and non-streaming) verify Keystone's fail-closed `HTTP 400 cache_salt_required` router gate. Note that decode ranges on `Qwen4`, `Qwen3.8`, and `Cascade-3` come from short `10–12`-token passkey completions and are therefore noisy across individual turns.

---

## Executive Findings

1. **Dense BF16 (`Muse-Glimmer-1.5-30B`) on vLLM + Shardio KV `v0.9.1` (`turboquant35`) delivers strong post-eviction recovery across both Standard and ZDR:** Warm TTFT drops **`7.47×` / `7.02×`** (`3.4041 / 3.4129 s` → **`0.4554 / 0.4860 s`**) in Standard mode and **`6.55×` / `7.01×`** (`0.5195 / 0.4868 s`) in ZDR mode, with **`10/10` passkey recall**, `0` cross-salt leakage, `HTTP 400` unsalted rejection in `0.8 / 1.9 ms`, and `-0.6%` mean decode delta (`26.7–26.9` → `26.5–26.8 tok/s`). Because `turboquant35` is a lossy KV codec, restored turns produced different completion lengths than cold turns (`166→219` / `232→271` tokens) while keeping `10/10` passkey accuracy.
2. **SGLang `1.0.1` HiCache L3 + Shardio KV `v0.9.1` preserves decode throughput on MoEs (`Qwen4-35B-A3B` & `Cascade-3`):** On `Qwen4-35B-A3B` NVFP4, SGLang + Shardio KV (`fp8`) kept `155.3–171.0 tok/s` decode (`169.4–169.5 tok/s` on `T4`/`T5`) and hit **`0.0793 s` (`79 ms`, `7.22×` faster TTFT)** on `T5` (single-sample observation after a `10.0163 s` `T4` return). On `vLLM`, `requires_piecewise_for_cudagraph()` reduced single-stream decode sharply on 3B-active MoEs (`153.1–160.2 → 64.8–70.2 tok/s` Std / `50.8–60.7 tok/s` ZDR on Qwen4, where `T4` was `0.8169 / 0.9121 s` and `T5` was `0.2312 / 0.2340 s`; `181.5–262.6 → 70.5–77.9 tok/s` on Cascade-3), while remaining the required path for **ZDR (`retention: zero`)** per-request `cache_salt` isolation. On `Cascade-3`, both vLLM and SGLang retained all six tenants inside `1 GiB` VRAM, so L3 eviction was not exercised and no TTFT speedup was measured.
3. **Live safety catch — `Qwen3.8-27B` vLLM + Shardio KV `v0.9.1` (`fp8`) GDN restore corruption (HELD BACK):** On both `vLLM 0.36.0` (`c=8,000`) and `vLLM 0.35.0` with `--prefix-cache-retention-interval 1600` (`c=14,400`), cold and cross-salt turns passed `7/7`, **but warm-restored turns `T4` and `T5` emitted corrupted output (`0/2` passkey: `SetActivezzzzzz...`, `ubezzzzzz...`, `qxzzzzzz...`)**. No vLLM Shardio KV bundle is published for `Qwen3.8-27B` until `shardiokv_vllm` GDN state restoration on `Qwen3.8-27B` is fixed; the failing receipts are preserved below as negative evidence.
4. **Native `Magnitude` (`engine: magnitude`, ADR 0061, native-only) passes `28/28` passkey checks across all 4 models and leads `Qwen3.8-27B` decode:** Running through Keystone `v0.9.0`, Magnitude reaches **`114.1–164.0 tok/s`** (`139.96 tok/s` mean — **`1.91×` mean** over SGLang `73.47 tok/s`, **`1.55–2.78×`** across single-turn ranges vs vLLM `59.0–59.6`, TensorFold `63.7–64.1`, llama.cpp `69.7–70.1` steady, and SGLang `73.3–73.8`), `85.8–166.3 tok/s` (`116.49` mean) on `Qwen4-35B-A3B` split NVFP4 GGUF, and `165.2–217.3 tok/s` (`201.20` mean) on `Cascade-3` Q5_0.
5. **External RAM caching outside Keystone `cache:` (`llama.cpp` proxy & `TensorFold` bridge):**
   - `shardiokv proxy --engine llamacpp` passed `100%` passkey recall with `X-Shardio-Cache: MISS` Bearer-token isolation at the proxy layer and zero decode penalty across all 4 models. On **`T5`**, warm TTFT improved on Muse-Glimmer (**`2.26×`**, `3.4190→1.5097 s`), Cascade-3 (**`1.63×`**, `1.4309→0.8765 s`), and Qwen3.8 (**`1.52×`**, `4.5215→2.9717 s`), and was flat on Qwen4 (`0.99×`, `1.5889→1.6005 s`); on **`T4`**, only Muse-Glimmer improved (`1.42×`, `3.3161→2.3374 s`) while Qwen3.8 (`0.97×`), Cascade-3 (`0.94×`), and Qwen4 (`0.58×`) were slower than baseline.
   - `ShardioTensorFoldBridge` completed a live `.st` snapshot round-trip on `Cascade-3`: syncing `7` files (`196,625,120` bytes = `187.5 MiB`) to RAM in `0.6792 s` (`~289 MB/s`), wiping disk + cold-restarting TensorFold, hydrating `7` files (`196,625,120` bytes, matched by byte count) back in `0.9436 s` (`~208 MB/s`), and purging `198` chunks (`207,618,048` bytes). However, post-restart turns `T4`/`T5` still recorded `cached_tokens = 0` (`0.7011 / 0.6976 s`, no warm TTFT hit).

---

## Model 1 — `Muse-Glimmer-1.5-30B`

Prompts: `14,419–14,919` tokens (`vLLM`, `5` evictors / `7` tenants), `14,420–14,920` tokens (`SGLang`, `8` evictors / `10` tenants), `12,019–12,024` tokens (`llama.cpp`, `TensorFold`, `Magnitude`, `4` tenants).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`1536 MiB` KV) | `Muse-Glimmer-1.5-30B` BF16 (`4bc2b405`) | `10/10` | `3.3863 s` | `3.4041 / 3.4129 s` | `0 / 0` | `5.4960 s` (`0`) | `26.7–26.9` | `57,906 MiB` | [json](bench/muse-glimmer-1.5-30b/vllm-bf16-evict-baseline.json) |
| **`vLLM 0.36.0` + Shardio KV Std (`tq35`)** | `Muse-Glimmer-1.5-30B` BF16 (`4bc2b405`) | **`10/10`** | `3.4296 s` | **`0.4554 / 0.4860 s`** (`7.47× / 7.02×`) | **`14,400 / 14,400`** | `3.4691 s` (`0`) | `26.5–26.8` | `58,062 MiB` | [json](bench/muse-glimmer-1.5-30b/vllm-bf16-evict-skv-tq35.json) |
| **`vLLM 0.36.0` + Shardio KV ZDR (`tq35`)** | `Muse-Glimmer-1.5-30B` BF16 (`4bc2b405`) | **`10/10`** | `3.4428 s` | **`0.5195 / 0.4868 s`** (`6.55× / 7.01×`) | **`14,400 / 14,400`** | `3.4703 s` (`0`) | `26.5–26.8` | `58,060 MiB` | [json](bench/muse-glimmer-1.5-30b/vllm-bf16-evict-skv-zdr.json) |
| `SGLang 1.0.1` Baseline (`2 GiB` KV) | `Muse-Glimmer-1.5-30B` BF16 (`4bc2b405`) | `12/12` | `3.7938 s` | `0.2242 / 0.2134 s` (VRAM) | `14,419 / 14,420` | — | `28.4–28.8` | `70,024 MiB` | [json](bench/muse-glimmer-1.5-30b/sglang-bf16-evict-baseline.json) |
| `SGLang 1.0.1` + Shardio KV (`tq35`) | `Muse-Glimmer-1.5-30B` BF16 (`4bc2b405`) | `12/12` | `3.7601 s` | `0.1941 / 0.2167 s` (VRAM) | `14,419 / 14,420` | — | `28.3–28.7` | `70,174 MiB` | [json](bench/muse-glimmer-1.5-30b/sglang-bf16-evict-skv-tq35.json) |
| `llama.cpp 1.2.0-dev` Baseline | `Muse-Glimmer-1.5-30B-GGUF` Q4_K (`916bf4e6`) | `6/6` | `4.3006 s` | `3.3161 / 3.4190 s` | `145 / 145` | — | `79.6–81.0` | `15,376 MiB` | [json](bench/muse-glimmer-1.5-30b/llamacpp-baseline.json) |
| **`llama.cpp 1.2.0-dev` + `shardiokv proxy`** | `Muse-Glimmer-1.5-30B-GGUF` Q4_K (`916bf4e6`) | **`7/7`** | `4.7795 s` | **`2.3374 / 1.5097 s`** (`1.42× / 2.26×`) | **`12,014 / 12,015`** | `3.4218 s` (`MISS`, `145` sys) | `79.7–80.4` | `15,378 MiB` | [json](bench/muse-glimmer-1.5-30b/llamacpp-shardiokv-proxy.json) |
| `TensorFold 1.4.10` Baseline *(no disk cache)* | `Muse-Glimmer-1.5-30B-INT4` (`a40eef96`) | `6/6` | `3.8920 s` | `0.1585 / 0.0952 s` (VRAM) | `12,017 / 12,018` | — | `68.1–71.8` | `15,186 MiB` | [json](bench/muse-glimmer-1.5-30b/tensorfold-baseline-256.json) |
| **`Magnitude 0.1.0`** *(native-only, `affine-k8v4`)* | `Muse-Glimmer-1.5-30B-Magnitude` EQ4 (`ace4b7c9`) | **`7/7`** | `4.8959 s` | `4.0830 / 9.1943 s` | `0 / 0` | `4.0767 s` (`0`) | `32.0–36.8` | `16,086 MiB` | [json](bench/muse-glimmer-1.5-30b/magnitude-eq4-native.json) |

*Notes:* TensorFold CUDA explicitly refuses `--prompt-cache-disk` for Muse-Glimmer. On `llama.cpp + shardiokv proxy`, daemon RSS was `1.58 GiB` (`1,660,560 KiB`); `T6` returned `X-Shardio-Cache: MISS` at the proxy while `llama-server` matched the `145`-token shared system prefix (same as baseline). ZDR unsalted gate returned `HTTP 400` in `0.8 ms` (stream) / `1.9 ms` (non-stream). On `SGLang`, `2 GiB` radix VRAM held all `10` tenants without eviction, so L3 was not exercised.

**Shipped Wave 1 recipes:** [`vllm/muse-glimmer-1.5-30b-bf16-shardiokv-96gib`](../../vllm/muse-glimmer-1.5-30b-bf16-shardiokv-96gib/) · [`magnitude/muse-glimmer-1.5-30b-eq4-24gib`](../../magnitude/muse-glimmer-1.5-30b-eq4-24gib/).

---

## Model 2 — `Qwen4-35B-A3B` (30 GDN + 10 QSA Hybrid MoE)

Prompts: `14,817–15,276` tokens across all engines (`5` tenants / `3` evictors on vLLM, `6` tenants / `4` evictors on SGLang, `4` tenants / `2` evictors on llama.cpp & Magnitude; `10–11`-token completions).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.35.0` Baseline (`704 MiB` KV) | `shardiolabs/Qwen4-35B-A3B-NVFP4` (`beb441a3`) | `8/8` | `0.8455 s` | `0.5380 / 0.5194 s` | `0 / 0` | `0.5189 s` (`0`) | `153.1–160.2` | `26,398 MiB` | [json](bench/qwen4-35b-a3b/vllm-baseline.json) |
| **`vLLM 0.35.0` + Shardio KV Std (`fp8`)** | `shardiolabs/Qwen4-35B-A3B-NVFP4` (`beb441a3`) | **`8/8`** | `0.8181 s` | `0.8169 /` **`0.2312 s`** (`0.66× / 2.25×`) | **`14,784 / 14,784`** | `0.6763 s` (`0`) | `64.8–70.2` | `26,426 MiB` | [json](bench/qwen4-35b-a3b/vllm-shardiokv-fp8.json) |
| **`vLLM 0.35.0` + Shardio KV ZDR (`fp8`)** | `shardiolabs/Qwen4-35B-A3B-NVFP4` (`beb441a3`) | **`8/8`** | `0.7640 s` | `0.9121 /` **`0.2340 s`** (`0.59× / 2.22×`) | **`14,784 / 14,784`** | `0.7608 s` (`0`) | `50.8–60.7` | `26,426 MiB` | [json](bench/qwen4-35b-a3b/vllm-shardiokv-zdr.json) |
| `SGLang 1.0.1` Baseline (`1 GiB` KV) | `RadixArk/Qwen4-35B-A3B-NVFP4` (`b5e5f103`) | `8/8` | `0.8876 s` | `0.5711 / 0.5728 s` | `0 / 0` | — | `148.6–160.5` | `32,360 MiB` | [json](bench/qwen4-35b-a3b/sglang-baseline.json) |
| **`SGLang 1.0.1` + Shardio KV HiCache (`fp8`)** | `RadixArk/Qwen4-35B-A3B-NVFP4` (`b5e5f103`) | **`8/8`** | `2.1795 s` | `10.0163 /` **`0.0793 s`** (`0.06× / 7.22×`) | **`14,784 / 14,784`** | — | **`155.3–171.0`** | `32,652 MiB` | [json](bench/qwen4-35b-a3b/sglang-shardiokv-fp8.json) |
| `llama.cpp 1.2.0-dev` Baseline | `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M (`3491e7cd`) | `6/6` | `1.6445 s` | `1.5836 / 1.5889 s` | `13 / 13` | — | `130.1–147.0` | `21,084 MiB` | [json](bench/qwen4-35b-a3b/llamacpp-baseline.json) |
| `llama.cpp 1.2.0-dev` + `shardiokv proxy` | `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M (`3491e7cd`) | `7/7` | `7.8304 s` | `2.7501 / 1.6005 s` (`0.58× / 0.99×`) | `14,813 / 14,815` | `1.7835 s` (`MISS`, `13` sys) | `125.8–147.5` | `21,084 MiB` | [json](bench/qwen4-35b-a3b/llamacpp-shardiokv-proxy.json) |
| **`Magnitude 0.1.0`** *(native-only, `affine-k8v4`)* | `magnitudedev/Qwen4-35B-A3B-GGUF` NVFP4 (`8cc98e98`) | **`7/7`** | `5.6829 s` | `4.1673 / 4.1893 s` | `0 / 0` | `5.9219 s` (`0`) | `85.8–166.3` (`116.5` avg) | `26,070 MiB` | [json](bench/qwen4-35b-a3b/magnitude-nvfp4.json) |
| `TensorFold 1.4.10` | `shardiolabs/Qwen4-35B-A3B-NVFP4` | *Unsupported* | — | — | — | — | — | — | — |

*Notes:* TensorFold `1.4.10` returned `UnsupportedCheckpoint` (`flashnext: config.json's hidden_size differs from the supported Flash Next CUDA layout`). On `llama.cpp + shardiokv proxy`, daemon RSS was `1.79 GiB` (`1,880,760 KiB`); `T6` returned `X-Shardio-Cache: MISS` while `llama-server` matched the `13`-token system prefix (same as baseline), and hybrid GDN + KV state restore did not beat `1.59 s` cold prefill. ZDR unsalted gate returned `HTTP 400` in `1.3 ms` (stream) / `2.1 ms` (non-stream).

**Shipped Wave 1 recipes:** [`vllm/qwen4-35b-a3b-nvfp4-shardiokv-48gib`](../../vllm/qwen4-35b-a3b-nvfp4-shardiokv-48gib/) · [`sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib`](../../sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib/) · [`magnitude/qwen4-35b-a3b-nvfp4-36gib`](../../magnitude/qwen4-35b-a3b-nvfp4-36gib/).

---

## Model 3 — `Qwen3.8-27B` (48 GDN + 16 Attention Dense Hybrid)

Prompts: `14,806–15,305` tokens across all engines (`6` tenants / `4` evictors on vLLM & SGLang, `4` tenants / `2` evictors on llama.cpp, TensorFold & Magnitude; `10–11`-token completions except TensorFold `69–110` and corrupted vLLM turns `64`).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`1536 MiB` KV) | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | `9/9` | `1.6902 s` | `1.4153 / 1.4171 s` | `0 / 0` | `1.4217 s` (`0`) | `59.0–59.6` | `24,786 MiB` | [json](bench/qwen3.8-27b/vllm-baseline.json) |
| **FAIL (HELD BACK):** `vLLM 0.36.0` + SKV Std (`fp8`) | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | **`7/9` (`T4/T5` CORRUPT)** | `1.4985 s` | `0.7856 / 0.7698 s` | `8,000 / 8,000` | `1.4583 s` (`0`) | `58.9–63.9` | `24,782 MiB` | [json](bench/qwen3.8-27b/vllm-shardiokv-fp8.json) |
| **FAIL (HELD BACK):** `vLLM 0.36.0` + SKV ZDR (`fp8`) | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | **`7/9` (`T4/T5` CORRUPT)** | `1.4902 s` | `0.7959 / 0.7810 s` | `8,000 / 8,000` | `1.4908 s` (`0`) | `57.9–64.2` | `24,782 MiB` | [json](bench/qwen3.8-27b/vllm-shardiokv-zdr.json) |
| **FAIL (HELD BACK):** `vLLM 0.35.0` + SKV (`interval=1600`) | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | **`7/9` (`T4/T5` CORRUPT)** | `1.5467 s` | `0.6532 / 0.2268 s` | `14,400 / 14,400` | `1.4981 s` (`0`) | `59.6–64.3` | `24,870 MiB` | [json](bench/qwen3.8-27b/vllm035-shardiokv-fp8.json) |
| `SGLang 1.0.1` Baseline (`1536 MiB` KV) | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | `8/8` | `1.6260 s` | `1.4694 / 1.4717 s` | `0 / 0` | — | `73.3–73.8` | `28,244 MiB` | [json](bench/qwen3.8-27b/sglang-baseline.json) |
| `SGLang 1.0.1` + Shardio KV (`fp8`) *(0 L3 hits)* | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | `8/8` | `1.6351 s` | `1.5114 / 1.5091 s` | `0 / 0` | — | `73.1–73.8` | `27,292 MiB` *(pre)* | [json](bench/qwen3.8-27b/sglang-shardiokv-fp8.json) |
| `llama.cpp 1.2.0-dev` Baseline | `unsloth/Qwen3.8-27B-GGUF` Q4_K_XL (`4af51b35`) | `6/6` | `6.0457 s` | `4.9762 / 4.5215 s` | `0 / 0` | — | `19.7–70.1` *(69.7–70.1 steady)* | `17,514 MiB` | [json](bench/qwen3.8-27b/llamacpp-baseline.json) |
| **`llama.cpp 1.2.0-dev` + `shardiokv proxy`** | `unsloth/Qwen3.8-27B-GGUF` Q4_K_XL (`4af51b35`) | **`7/7`** | `7.2492 s` | `5.1557 /` **`2.9717 s`** (`0.97× / 1.52×`) | **`14,802 / 14,804`** | `4.5689 s` (`MISS`, `0`) | `63.3–70.2` | `17,512 MiB` | [json](bench/qwen3.8-27b/llamacpp-shardiokv-proxy.json) |
| `TensorFold 1.4.10` Baseline | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | `6/6` | `3.2841 s` | `0.6178 / 0.6195 s` (VRAM) | `12,288 / 12,288` | — | `63.7–64.1` | `22,102 MiB` | [json](bench/qwen3.8-27b/tensorfold-baseline.json) |
| `TensorFold 1.4.10` + `ShardioTensorFoldBridge` | `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3`) | `5/5` | `3.2226 s` *(T1)* | `3.4708 / 3.2417 s` *(16 B meta only)* | `0 / 0` | `3.2561 s` (`0`) | `63.8–64.1` | `22,100 MiB` | [json](bench/qwen3.8-27b/tensorfold-shardiokv.json) |
| **`Magnitude 0.1.0`** *(native-only, `affine-k8v4`)* | `unsloth/Qwen3.8-27B-GGUF` Q4_K_XL (`4af51b35`) | **`7/7`** | `6.8043 s` | `5.7968 / 7.1613 s` | `0 / 0` | `5.8102 s` (`0`) | **`114.1–164.0`** (`140.0` avg) | `23,832 MiB` | [json](bench/qwen3.8-27b/magnitude-q4kxl.json) |

*Notes:* **No vLLM or SGLang Shardio KV bundle is published for `Qwen3.8-27B` in Wave 1:** vLLM Shardio KV `v0.9.1` corrupted warm-restored GDN outputs (`T4`/`T5` emitted `SetActivezzzzzz...`, `ubezzzzzz...`, `qxzzzzzz...`) on both vLLM `0.36.0` and `0.35.0`, while SGLang HiCache L3 recorded `0` L3 prefix hits on `Qwen3.8-27B` (safe, `8/8` passkey, no speedup). On `llama.cpp + shardiokv proxy`, daemon RSS was `3.75 GiB` (`3,933,116 KiB`).

**Shipped Wave 1 recipe:** [`magnitude/qwen3.8-27b-q4kxl-32gib`](../../magnitude/qwen3.8-27b-q4kxl-32gib/).

---

## Model 4 — `Nemotron-Cascade-3-30B-A3B` (Mamba2 + 6-Layer Attention MoE)

Prompts: `15,267–15,728` tokens across all engines (`6` tenants / `4` evictors on vLLM & SGLang, `4` tenants / `2` evictors on llama.cpp, TensorFold & Magnitude; `10–12`-token completions except TensorFold `193–512`).

| Engine / Arm | Checkpoint (Pinned) | Passkey | Cold Avg TTFT | T4 / T5 Return TTFT | T4 / T5 Cached | T6 Probe | Decode (tok/s) | Post VRAM | Receipt |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `vLLM 0.36.0` Baseline (`1 GiB` KV) | `shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` (`5d13b5a0`) | `9/9` | `0.3729 s` | `0.0996 / 0.0990 s` (VRAM) | `14,784 / 14,784` | `0.3604 s` (`0`) | `181.5–262.6` | `23,520 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/vllm-baseline.json) |
| **`vLLM 0.36.0` + Shardio KV Std (`tq35`)** | `shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` (`5d13b5a0`) | **`9/9`** | `0.4490 s` | `0.1564 / 0.1583 s` (VRAM) | `14,784 / 14,784` | `0.4157 s` (`0`) | `70.5–74.7` | `23,556 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/vllm-shardiokv-tq35.json) |
| **`vLLM 0.36.0` + Shardio KV ZDR (`tq35`)** | `shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` (`5d13b5a0`) | **`9/9`** | `0.4470 s` | `0.1618 / 0.1773 s` (VRAM) | `14,784 / 14,784` | `0.4163 s` (`0`) | `71.6–77.9` | `23,466 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/vllm-shardiokv-zdr.json) |
| `SGLang 1.0.1` Baseline (`1 GiB` KV) | `shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` (`5d13b5a0`) | `8/8` | `0.5097 s` | `0.0916 / 0.0873 s` (VRAM) | `15,232 / 15,232` | — | `229.1–240.7` | `31,142 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/sglang-baseline.json) |
| `SGLang 1.0.1` + Shardio KV HiCache (`tq35`) *(L3 not exercised)* | `shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` (`5d13b5a0`) | `8/8` | `0.5007 s` | `0.0915 / 0.0841 s` (VRAM) | `15,232 / 15,232` | — | `202.2–248.8` | `30,776 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/sglang-shardiokv-tq35.json) |
| `llama.cpp 1.2.0-dev` Baseline | `0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF` Q5_0 (`d08ccfad`) | `6/6` | `3.0610 s` | `1.4431 / 1.4309 s` | `6 / 6` | — | `253.9–266.9` | `21,390 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/llamacpp-baseline.json) |
| **`llama.cpp 1.2.0-dev` + `shardiokv proxy`** | `0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF` Q5_0 (`d08ccfad`) | **`7/7`** | `3.8338 s` | `1.5350 /` **`0.8765 s`** (`0.94× / 1.63×`) | **`15,265 / 15,266`** | `1.5000 s` (`MISS`, `6` sys) | **`249.6–268.0`** | `21,390 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/llamacpp-shardiokv-proxy.json) |
| `TensorFold 1.4.10` Baseline | `dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` (`5f78366d`) | `3/6` *(512-tok think cap)* | `0.7429 s` | `0.1053 / 0.1097 s` (VRAM) | `15,262 / 15,263` | — | **`333.5–336.3`** | `18,784 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/tensorfold-baseline.json) |
| `TensorFold 1.4.10` + `ShardioTensorFoldBridge` | `dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` (`5f78366d`) | `2/5` *(512-tok think cap)* | `0.7063 s` *(T1)* | `0.7011 / 0.6976 s` *(no warm hit)* | `0 / 0` | `0.6866 s` (`0`) | **`327.5–336.4`** | `18,782 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/tensorfold-shardiokv.json) |
| **`Magnitude 0.1.0`** *(native-only, `affine-k8v4`)* | `0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF` Q5_0 (`d08ccfad`) | **`7/7`** | `1.0812 s` | `1.0555 / 1.0607 s` | `0 / 0` | `1.0504 s` (`0`) | `165.2–217.3` (`201.2` avg) | `23,354 MiB` | [json](bench/nemotron-cascade-3-30b-a3b/magnitude-q50.json) |

*Notes:* On both `vLLM` and `SGLang`, `1 GiB` GPU KV held all six tenants in VRAM so L3 eviction was not exercised and no TTFT speedup over baseline was measured. On `TensorFold`, the harness used `max_tokens=512` while MLX-4bit Cascade-3 spent >512 tokens in reasoning on Tenant A/E1 turns (Tenant B passed cleanly); `ShardioTensorFoldBridge` synced `7` files (`196,625,120` bytes = `187.5 MiB` of real `.st` snapshots) in `0.6792 s`, wiped disk + restarted TensorFold, hydrated `7` files (`196,625,120` bytes, matched by byte count) in `0.9436 s`, and purged `198` chunks (`207,618,048` bytes, daemon RSS `204 MiB`), but post-restart turns `T4`/`T5` still showed `cached_tokens = 0` (`0.7011 / 0.6976 s`, no warm TTFT hit). On `llama.cpp + shardiokv proxy`, daemon RSS was `997 MiB` (`1,021,252 KiB`), and `T6` returned `X-Shardio-Cache: MISS` while `llama-server` matched the `6`-token system prefix (same as baseline). ZDR unsalted gate returned `HTTP 400` in `1.1 ms` (stream) / `1.8 ms` (non-stream).

**Shipped Wave 1 recipes:** [`vllm/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib/) · [`sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib`](../../sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib/) · [`magnitude/nemotron-cascade-3-30b-a3b-q5-32gib`](../../magnitude/nemotron-cascade-3-30b-a3b-q5-32gib/).
