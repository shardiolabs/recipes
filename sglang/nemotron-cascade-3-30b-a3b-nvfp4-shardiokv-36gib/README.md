# Nemotron-Labs Cascade-3 30B-A3B NVFP4 on SGLang 1.0.1 + Shardio KV v0.9.1 HiCache L3 (36 GiB+ GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4) at pinned revision `5d13b5a0b2e3589451d0ed1b43cbe4728191b1f6` on stock **SGLang 1.0.1** with **Shardio KV v0.9.1** (`turboquant35` codec, `8 GiB` host RAM pool) attached as SGLang's HiCache L3 backend via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). Preserves **`FULL` CUDA graphs** (`202.2–248.8 tok/s`, `233.0–235.5 tok/s` warm) with `84–92 ms` warm TTFT and zero remote code (`--attention-backend triton` avoids SM120 default attention corruption on `nemotron_h`).

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow:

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

- **Why `min_memory_gib: 36`:** Keystone measured **`31.28 GiB`** GPU startup peak (`30,776 MiB` post-workload VRAM) and **`15.61 GiB`** host RAM startup peak (including the 8 GiB Shardio KV pool). Because Keystone reserves `max(384 MiB, 5%)` on discrete GPUs (`1.6 GiB` on a 32 GiB card → `30.4 GiB` available), this bundle targets `36 GiB+` discrete GPUs.
- **Shipped `kv_cache: 4GiB` vs. benchmark `1GiB`:** The shipped `deployment.yaml` sets `memory.request: 30GiB` and `memory.kv_cache: 4GiB` (`context_length: 65536`, `max_concurrent_requests: 4`). The live verification below ran with `memory.kv_cache: 1GiB` and `context_length: 20480` (`31,142 / 30,776 MiB` post-workload VRAM).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Measured through Keystone `v0.9.0` + stock `SGLang 1.0.1` + Shardio KV `v0.9.1` (`turboquant35`) across five tenants (`15,268–15,727` prompt tokens, `1 GiB` KV arm). Raw receipts: [`sglang-baseline.json`](bench/sglang-baseline.json), [`sglang-shardiokv-tq35.json`](bench/sglang-shardiokv-tq35.json).

| Turn / Metric | Stock SGLang 1.0.1 | Shardio KV v0.9.1 HiCache L3 |
| :--- | ---: | ---: |
| **Cold prefill + save (avg)** | `0.5097 s` | `0.5007 s` |
| **T4 Tenant A return** | `0.0916 s` (`15,232 / 15,268`) | `0.0915 s` (`15,232 / 15,268`) |
| **T5 Tenant B return** | `0.0873 s` (`15,232 / 15,269`) | **`0.0841 s`** (`15,232 / 15,269`) |
| **T4 / T5 End-to-End Total** | `0.1299 / 0.1296 s` | `0.1302 / 0.1266 s` |
| **Passkey recall** | `8/8` | `8/8` (`16/16` total) |
| **Decode throughput (`FULL` CUDA graphs)** | `229.1–240.7 tok/s` | **`202.2–248.8 tok/s`** (`233.0–235.5` warm) |
| **GPU VRAM (`1 GiB` KV arm, post-workload)** | `31,142 MiB` (`31.68 GiB` startup) | `30,776 MiB` (`31.28 GiB` startup) |
