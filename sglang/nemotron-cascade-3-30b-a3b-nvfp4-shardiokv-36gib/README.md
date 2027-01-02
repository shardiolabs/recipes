# Nemotron-Labs Cascade-3 30B-A3B NVFP4 on SGLang 1.0.1 + Shardio KV v0.9.1 HiCache L3 (36 GiB+ GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4) at pinned revision `5d13b5a0b2e3589451d0ed1b43cbe4728191b1f6` (`18.90 GiB` source files per [`bench/keystone-startup.json`](bench/keystone-startup.json)) on stock **SGLang 1.0.1** with **Shardio KV v0.9.1** (`turboquant35` codec, `8 GiB` host RAM pool) attached as SGLang's HiCache L3 backend via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). Preserves full decode speed (`202.2–248.8 tok/s`, `233.0–235.5 tok/s` on `T4`/`T5`) with zero remote code (`--attention-backend triton` avoids SM120 default attention corruption on `nemotron_h`). **Note:** In the `1 GiB` KV test arm below, baseline and Shardio KV both hit SGLang's in-VRAM radix cache (`15,232` cached tokens), so L3 RAM eviction was not exercised and no TTFT benefit over stock SGLang was measured.

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow (if `shardiokv-0-9-1` is not yet installed on the host, `bundle setup` will pause after import; install the cache profile with `keystone cache install --bundle shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib` and `--confirm <CACHE_DIGEST>`, then re-run `bundle setup`):

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the values printed by each preview/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle add shardio-sglang/shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib

# 1. Install stock SGLang 1.0.1 and Shardio KV v0.9.1
keystone engine install --bundle shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib
# keystone engine install --bundle shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib
# keystone cache install --bundle shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib --confirm <CACHE_DIGEST>

# 2. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib --activate
keystone bundle deploy shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib \
  --variant linux-x86_64-36gib --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

> **Standard retention only (no `retention: zero`):** Under Keystone ADR 0059 A3, `retention: zero` with Shardio KV requires `vllm` for per-request `cache_salt` isolation. For Zero Data Retention deployments, use [`vllm/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib/).

## Sizing & Architecture Notes

- **Why `min_memory_gib: 36`:** In the `20,480`-context / `1 GiB` KV test arm (`memory.request: 30GiB`), Keystone measured **`31.28 GiB`** GPU startup peak (`30,776 MiB` post-workload VRAM) and **`15.61 GiB`** host RAM startup peak (including the 8 GiB Shardio KV pool; [`bench/keystone-startup.json`](bench/keystone-startup.json)). Because Keystone reserves `max(384 MiB, 5%)` on discrete GPUs (`1.6 GiB` on a 32 GiB card → `30.4 GiB` available), this bundle targets `36 GiB+` discrete GPUs.
- **Shipped config vs. measured `1 GiB` arm:** The shipped `deployment.yaml` sets `context_length: 65536`, `max_concurrent_requests: 4`, `memory.request: 30GiB`, and `memory.kv_cache: 4GiB` (unmeasured at `65k` / `4 GiB` KV / `C4`). The live single-stream (`C1`) verification below ran with `context_length: 20480` and `memory.kv_cache: 1GiB` (`31,142 / 30,776 MiB` post-workload VRAM).
- **L3 not exercised in this arm (no measured TTFT benefit):** Both stock SGLang and Shardio KV hit SGLang's in-VRAM radix cache on `T4` and `T5` (`15,232` cached tokens; `0.0916 / 0.0873 s` vs `0.0915 / 0.0841 s`). This test verifies HiCache L3 startup stability, `8/8` passkey recall, and zero decode regression (`233.0–235.5 tok/s` warm), not post-eviction L3 recovery.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + stock `SGLang 1.0.1` + Shardio KV `v0.9.1` (`turboquant35`) across six tenants (`4` evictors, `15,268–15,727` prompt tokens, `8` turns, `20,480` context / `1 GiB` KV arm, `10–12`-token completions; no `T6` cross-salt turn because SGLang does not support per-request `cache_salt`). Raw receipts: [`sglang-baseline.json`](bench/sglang-baseline.json), [`sglang-shardiokv-tq35.json`](bench/sglang-shardiokv-tq35.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Turn / Metric | Stock SGLang 1.0.1 | Shardio KV v0.9.1 HiCache L3 |
| :--- | ---: | ---: |
| **Cold prefill + save (avg)** | `0.5097 s` | `0.5007 s` |
| **T4 Tenant A return (VRAM hit)** | `0.0916 s` (`15,232 / 15,268`) | `0.0915 s` (`15,232 / 15,268`) |
| **T5 Tenant B return (VRAM hit)** | `0.0873 s` (`15,232 / 15,269`) | `0.0841 s` (`15,232 / 15,269`) |
| **T4 / T5 End-to-End Total** | `0.1299 / 0.1296 s` | `0.1302 / 0.1266 s` |
| **Passkey recall** | `8/8` | `8/8` (`16/16` total) |
| **Decode throughput (`10–12`-tok completions)** | `229.1–240.7 tok/s` | `202.2–248.8 tok/s` (`233.0–235.5` on `T4`/`T5`) |
| **GPU VRAM (`1 GiB` KV arm, post-workload)** | `31,142 MiB` (`31.68 GiB` startup) | `30,776 MiB` (`31.28 GiB` startup) |
