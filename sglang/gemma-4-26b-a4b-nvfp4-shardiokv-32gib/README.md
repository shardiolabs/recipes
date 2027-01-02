# Gemma-4-26B-A4B NVFP4 on SGLang 1.0.1 + Shardio KV v0.9.1 HiCache L3 (32 GiB Discrete GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`nvidia/Gemma-4-26B-A4B-NVFP4`](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) at pinned revision `a19cfe00be84568a6867111c9a68c9c44fdcffe6` (`17.50 GiB` weights per [`bench/keystone-startup.json`](bench/keystone-startup.json)) on stock **SGLang 1.0.1** (`--moe-runner-backend flashinfer_cutlass`) with unmodified **Shardio KV v0.9.1** (`fp8` codec, `8 GiB` host RAM pool) attached as SGLang's HiCache L3 backend via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 2 5-Engine + Shardio KV comparison](../../comparisons/wave2-5engines-shardiokv-rtxpro6000/). Warm post-eviction TTFT dropped **`6.63× / 7.82×`** (`0.7631 / 0.7630 s` → **`0.1151 / 0.0976 s`**) with **`15,623 / 15,624`** (`99.99%`) tokens restored, **`8/8` passkey recall**, and `-0.4%` mean decode delta (`146.22` → `145.57 tok/s`). *(Evidence note: `daemon_mem` is `null` in the committed receipt and no separate L3 hit counter or connector trace was recorded to isolate Shardio KV L3 restores from SGLang HiCache's host RAM tier.)*

## Quickstart (Keystone >= 0.9.0)

Run the guided bundle flow (if `shardiokv-0-9-1` is not yet installed on the host, `bundle setup` will pause after import; install the cache profile with `keystone cache install --bundle shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib` and `--confirm <CACHE_DIGEST>`, then re-run `bundle setup`):

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path sglang/gemma-4-26b-a4b-nvfp4-shardiokv-32gib --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<REGISTRATION_PATH>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the values printed by each preview/install/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle add shardio-sglang/shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib

# 1. Install stock SGLang 1.0.1 and Shardio KV v0.9.1
keystone engine install --bundle shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib
# keystone engine install --bundle shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib
# keystone cache install --bundle shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib --confirm <CACHE_DIGEST>

# 2. After engine installation completes, register the installed prefix with the required option approval
keystone engine add <REGISTRATION_PATH> --name <ENGINE_PROFILE> --approve-option --moe-runner-backend

# 3. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib --activate
keystone bundle deploy shardio/sglang-gemma-4-26b-a4b-nvfp4-shardiokv-32gib \
  --variant linux-x86_64-32gib --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

> **Standard retention only (no `retention: zero`):** Under Keystone ADR 0059 A3, `retention: zero` with Shardio KV is supported only on `vllm` because SGLang HiCache uses a deployment-scoped salt rather than per-request `cache_salt` isolation.

## Sizing & Architecture Notes

- **Why `--moe-runner-backend flashinfer_cutlass`:** Two of Gemma-4-26B-A4B's 128 NVFP4 experts carry distinct `w1`/`w3` global scales; SGLang `1.0.1` requires `flashinfer_cutlass` on SM120 Blackwell.
- **Shipped config vs. measured forced-eviction arm:** The shipped `deployment.yaml` sets `memory.kv_cache: 4GiB` (`max_concurrent_requests: 2`, unmeasured at `4 GiB` KV / `C2`). To force GPU KV eviction (`cached_tokens = 14` on stock SGLang) across four intervening `15,624–16,083`-token tenants (`6` tenants total, `8` single-stream turns), the live benchmark below ran with `memory.kv_cache: 2GiB` (`28,672 / 28,350 MiB` post-workload VRAM; `29.25 GiB` Keystone device startup reservation).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-02)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + stock `SGLang 1.0.1` + unmodified Shardio KV `v0.9.1` (`fp8`) under the `2 GiB` KV forced-eviction override across six tenants (`4` evictors, `15,624–16,083` prompt tokens, `8` turns, `10–12`-token completions; no `T6` cross-salt turn because SGLang does not support per-request `cache_salt`). Raw receipts: [`sglang-baseline.json`](bench/sglang-baseline.json), [`sglang-shardiokv-fp8.json`](bench/sglang-shardiokv-fp8.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Turn / Metric | Stock SGLang 1.0.1 | SGLang 1.0.1 + Shardio KV v0.9.1 (`cache: on`, HiCache) |
| :--- | ---: | ---: |
| **Cold prefill + save (avg)** | `0.9673 s` | `0.9581 s` (`-0.95%`) |
| **T4 Tenant A return (evicted)** | `0.7631 s` (`14` cached) | **`0.1151 s`** (`6.63×`, `15,623 / 15,624`) |
| **T5 Tenant B return (evicted)** | `0.7630 s` (`14` cached) | **`0.0976 s`** (`7.82×`, `15,624 / 15,625`) |
| **T4 / T5 End-to-End Total** | `0.8230 / 0.8318 s` | **`0.1732 / 0.1620 s`** (`4.75× / 5.13×`) |
| **Passkey recall** | `8/8` | **`8/8`** (`16/16` total) |
| **Decode throughput (`10–12`-tok completions)** | `144.6–150.2 tok/s` (`146.22` mean) | `130.9–155.3 tok/s` (`145.57` mean; `154.9 / 155.3` on `T4`/`T5`) |
| **GPU VRAM (`2 GiB` KV arm, post-workload)** | `28,672 MiB` | `28,350 MiB` (`27.69 GiB`) |
