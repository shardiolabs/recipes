# Nemotron-Labs Cascade-3 30B-A3B NVFP4 on vLLM 0.36.0 + Shardio KV v0.9.1 (32 GiB GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4) at pinned revision `5d13b5a0b2e3589451d0ed1b43cbe4728191b1f6` (Mamba2 + 6-layer Attention MoE, `18.90 GiB` weights) on stock **vLLM 0.36.0** with **Shardio KV v0.9.1** (`turboquant35` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). For non-ZDR deployments on 36+ GiB GPUs where single-stream decode speed matters most, see [`sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib`](../../sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib/) (`202.2–248.8 tok/s`, `FULL` CUDA graphs preserved). This vLLM bundle provides **Zero Data Retention (`retention: zero`)** with per-request `cache_salt` isolation and verified cross-salt gating.

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path vllm/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the values printed by each preview/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle add shardio-vllm/shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib

# 1. Install stock vLLM 0.36.0 and Shardio KV v0.9.1
keystone engine install --bundle shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib
# keystone engine install --bundle shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib
# keystone cache install --bundle shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib --confirm <CACHE_DIGEST>

# 2. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib --activate
keystone bundle deploy shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib \
  --variant linux-x86_64-32gib --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

### Zero Data Retention (`retention: zero`) override

Do not edit `deployment.yaml` inside an imported bundle directory (doing so invalidates `content.json`). To run in RAM-only Zero Data Retention mode, copy `deployment.yaml` to a standalone file, add `retention: zero`, set `cache.profile: shardiokv-0-9-1` and `cache.max_ttl_secs: 300`, and deploy via `keystone deploy model --file <your-zdr-deployment.yaml> --activate --wait`. Under `retention: zero`, every inference request must include a non-empty `cache_salt`; unsalted requests are rejected at Keystone's router with `HTTP 400 cache_salt_required`.

## Sizing & Architecture Notes

- **Shipped `kv_cache: 4GiB` vs. benchmark `1GiB`:** The shipped `deployment.yaml` sets `memory.request: 28GiB` and `memory.kv_cache: 4GiB` (`context_length: 65536`, `max_concurrent_requests: 4`) for practical serving headroom on a 32 GiB GPU (`29.25 GiB` Keystone startup footprint). The live verification below ran with `memory.kv_cache: 1GiB` and `context_length: 20480` (`23,520 / 23,556 / 23,466 MiB` post-workload VRAM).
- **Why baseline also hit GPU prefix cache at `1 GiB`:** Because Cascade-3 has only 6 attention layers (the rest are Mamba2), `1 GiB` of GPU KV holds more than 4 × 15.3k-token tenants in VRAM simultaneously; Shardio KV's RAM pool comes into play once multi-tenant working sets exceed VRAM capacity or require cross-restart/ZDR-scoped RAM caching.
- **`PIECEWISE` CUDA graph decode trade-off:** On 3B-active MoE on `1.8 TB/s` RTX PRO 6000 Blackwell, `requires_piecewise_for_cudagraph()` reduces single-stream decode from `181.5–262.6 tok/s` (`FULL`) to `70.5–77.9 tok/s` (`PIECEWISE`).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Measured through Keystone `v0.9.0` + stock `vLLM 0.36.0` + Shardio KV `v0.9.1` (`turboquant35`) across six tenants (`15,268–15,727` prompt tokens, `1 GiB` KV arm). Raw receipts: [`vllm-baseline.json`](bench/vllm-baseline.json), [`vllm-shardiokv-tq35.json`](bench/vllm-shardiokv-tq35.json), [`vllm-shardiokv-zdr.json`](bench/vllm-shardiokv-zdr.json).

| Turn / Metric | Stock vLLM 0.36.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (avg)** | `0.3729 s` | `0.4490 s` | `0.4470 s` |
| **T4 Tenant A return** | `0.0996 s` (`14,784` GPU hit) | `0.1564 s` (`14,784` cached) | `0.1618 s` (`14,784` cached) |
| **T5 Tenant B return** | `0.0990 s` (`14,784` GPU hit) | `0.1583 s` (`14,784` cached) | `0.1773 s` (`14,784` cached) |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | `0.3604 s` (`0` cached) | `0.4157 s` (`0` cached) | `0.4163 s` (`0` cached) |
| **Passkey recall** | `9/9` | `9/9` | `9/9` (`27/27` total) |
| **Decode throughput** | `181.5–262.6 tok/s` (`FULL`) | `70.5–74.7 tok/s` (`PIECEWISE`) | `71.6–77.9 tok/s` (`PIECEWISE`) |
| **GPU VRAM (`1 GiB` KV arm, post-workload)** | `23,520 MiB` | `23,556 MiB` | `23,466 MiB` |
| **Unsalted `/v1/chat/completions`** | Not tested (no ZDR gate) | Not tested (no ZDR gate) | **`HTTP 400`** (`1.1 ms` stream / `1.8 ms` non-stream) |
