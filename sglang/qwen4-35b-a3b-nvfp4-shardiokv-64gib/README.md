# Qwen4-35B-A3B NVFP4 on SGLang 1.0.1 + Shardio KV v0.9.1 HiCache L3 (64 GiB+ Discrete GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) at pinned revision `b5e5f103d0413640b83981af5b9cb932fd0e6d53` (`43.70 GiB` source files per [`bench/keystone-startup.json`](bench/keystone-startup.json)) on stock **SGLang 1.0.1** with **Shardio KV v0.9.1** (`fp8` codec, `8 GiB` host RAM pool) attached as SGLang's HiCache L3 backend via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). SGLang + Shardio KV preserved full decode speed (`155.3–171.0 tok/s`, `169.4–169.5 tok/s` on `T4`/`T5`), with `T4` taking `10.0163 s` on the first L3 return and `T5` reaching **`0.0793 s` (`79 ms`, `7.22×` faster TTFT than baseline; single-sample observation)**.

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow (if `shardiokv-0-9-1` is not yet installed on the host, `bundle setup` will pause after import; install the cache profile with `keystone cache install --bundle shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib` and `--confirm <CACHE_DIGEST>`, then re-run `bundle setup`):

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the values printed by each preview/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle add shardio-sglang/shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib

# 1. Install stock SGLang 1.0.1 and Shardio KV v0.9.1
keystone engine install --bundle shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib
# keystone engine install --bundle shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib
# keystone cache install --bundle shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib --confirm <CACHE_DIGEST>

# 2. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib --activate
keystone bundle deploy shardio/sglang-qwen4-35b-a3b-nvfp4-shardiokv-64gib \
  --variant linux-x86_64-64gib --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

> **Standard retention only (no `retention: zero`):** Under Keystone ADR 0059 A3, `retention: zero` with Shardio KV is supported only on `vllm` because SGLang HiCache uses a deployment-scoped salt rather than per-request `cache_salt` isolation. For Zero Data Retention deployments, use [`vllm/qwen4-35b-a3b-nvfp4-shardiokv-48gib`](../../vllm/qwen4-35b-a3b-nvfp4-shardiokv-48gib/).

## Sizing & Architecture Notes

- **Why `min_memory_gib: 64` and `memory.request: 54GiB`:** The checkpoint weighs `43.70 GiB` on disk (`46,920,532,176` bytes; [`bench/keystone-startup.json`](bench/keystone-startup.json)). Because PLE tables are pinned in host RAM (`--ple-offload-embedding --ple-offload-backend pinned`), actual GPU usage was **`32,652 MiB`** post-workload (`32.75 GiB` Keystone-measured peak GPU startup + `26.14 GiB` peak host RAM in `bench/keystone-startup.json`). Because Keystone's default pre-startup admission sizes against full recorded weights before PLE offload, `memory.request: 54GiB` (`55.25 GiB` startup device reservation) satisfies admission cleanly on `64 GiB+` discrete GPUs.
- **Shipped config vs. measured forced-eviction arm:** The shipped `deployment.yaml` sets `memory.kv_cache: 4GiB` (`max_concurrent_requests: 2`, unmeasured at `4 GiB` KV / `C2`). To force GPU KV eviction (`cached_tokens = 0` on stock SGLang) across four intervening `14,817–15,276`-token tenants (`6` tenants total, `8` single-stream turns), the live benchmark below ran with `memory.kv_cache: 1GiB` (`32,360 / 32,652 MiB` post-workload VRAM).
- **Observed `T4` vs `T5` latency:** `T4` (the first restored L3 return) took `10.0163 s` while `T5` (the second restored L3 return) restored `14,784 / 14,819` tokens (`99.8%`) in **`0.0793 s` (`79 ms`, `7.22×` faster TTFT; `0.1383 s` E2E, `4.60×` faster)** at `169.5 tok/s` decode (single-sample observation for `T5`).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + stock `SGLang 1.0.1` + Shardio KV `v0.9.1` (`fp8`) under the `1 GiB` KV forced-eviction override across six tenants (`4` evictors, `14,817–15,276` prompt tokens, `8` turns, `10–11`-token completions; no `T6` cross-salt turn because SGLang does not support per-request `cache_salt`). Raw receipts: [`sglang-baseline.json`](bench/sglang-baseline.json), [`sglang-shardiokv-fp8.json`](bench/sglang-shardiokv-fp8.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Turn / Metric | Stock SGLang 1.0.1 | Shardio KV v0.9.1 HiCache L3 |
| :--- | ---: | ---: |
| **Cold prefill + save (avg)** | `0.8876 s` | `2.1795 s` |
| **T4 Tenant A return (evicted)** | `0.5711 s` (`0` cached) | `10.0163 s` (`0.06×`, `14,784 / 14,817`) |
| **T5 Tenant B return (evicted)** | `0.5728 s` (`0` cached) | **`0.0793 s`** (`7.22×`, `14,784 / 14,819`) |
| **T4 / T5 End-to-End Total** | `0.6278 / 0.6363 s` | `10.0695 /` **`0.1383 s`** (`4.60×` T5) |
| **Passkey recall** | `8/8` | `8/8` (`16/16` total) |
| **Decode throughput (`10–11`-tok completions)** | `148.6–160.5 tok/s` | **`155.3–171.0 tok/s`** (`169.4–169.5` on `T4`/`T5`) |
| **GPU VRAM (`1 GiB` KV arm, post-workload)** | `32,360 MiB` | `32,652 MiB` (`32.75 GiB` startup peak) |
