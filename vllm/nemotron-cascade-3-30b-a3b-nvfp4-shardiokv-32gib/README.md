# Nemotron-Labs Cascade-3 30B-A3B NVFP4 on vLLM 0.36.0 + Shardio KV v0.9.1 (32 GiB GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4) at pinned revision `5d13b5a0b2e3589451d0ed1b43cbe4728191b1f6` (Mamba2 + 6-layer Attention MoE, `18.90 GiB` source files per [`bench/keystone-startup.json`](bench/keystone-startup.json)) on stock **vLLM 0.36.0** with **Shardio KV v0.9.1** (`turboquant35` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). For non-ZDR deployments on 36+ GiB GPUs where single-stream decode speed matters most, see [`sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib`](../../sglang/nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-36gib/) (`202.2–248.8 tok/s`). This vLLM bundle provides **Zero Data Retention (`retention: zero`)** with per-request `cache_salt` isolation and verified cross-salt gating.

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow (if `shardiokv-0-9-1` is not yet installed on the host, `bundle setup` will pause after import; install the cache profile with `keystone cache install --bundle shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-shardiokv-32gib` and `--confirm <CACHE_DIGEST>`, then re-run `bundle setup`):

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

- **Shipped config vs. measured `1 GiB` arm:** The shipped `deployment.yaml` sets `context_length: 65536`, `max_concurrent_requests: 4`, `memory.request: 28GiB`, and `memory.kv_cache: 4GiB` (unmeasured at `65k` / `4 GiB` KV / `C4`). Keystone adds `1.25 GiB` device startup headroom above `memory.request` (`29.25 GiB` startup device reservation in [`bench/keystone-startup.json`](bench/keystone-startup.json), fitting within `30.4 GiB` available on a 32 GiB discrete GPU). The live single-stream (`C1`) verification below ran with `context_length: 20480` and `memory.kv_cache: 1GiB` (`23,520 / 23,556 / 23,466 MiB` post-workload VRAM).
- **L3 RAM eviction not exercised in this `1 GiB` arm (no measured TTFT benefit):** Because Cascade-3 has only 6 attention layers, `1 GiB` of GPU KV retained all six `15.3k`-token tenants in VRAM simultaneously (`14,784` cached tokens on baseline `T4`/`T5`). This verification proves connector stability (`9/9` passkey), cross-salt isolation (`T6 = 0` cached), and ZDR router gating (`HTTP 400` unsalted); it does not demonstrate a post-eviction TTFT speedup over stock vLLM.
- **Decode trade-off:** Because `shardiokv_vllm` disables full CUDA graph capture via `requires_piecewise_for_cudagraph()`, single-stream decode across these `10–12`-token completions dropped from `181.5–262.6 tok/s` (stock) to `70.5–74.7 tok/s` (Standard) and `71.6–77.9 tok/s` (ZDR).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + stock `vLLM 0.36.0` + Shardio KV `v0.9.1` (`turboquant35`) across six tenants (`4` evictors, `15,268–15,727` prompt tokens, `9` turns, `20,480` context / `1 GiB` KV arm, `10–12`-token completions). Raw receipts: [`vllm-baseline.json`](bench/vllm-baseline.json), [`vllm-shardiokv-tq35.json`](bench/vllm-shardiokv-tq35.json), [`vllm-shardiokv-zdr.json`](bench/vllm-shardiokv-zdr.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Turn / Metric | Stock vLLM 0.36.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (avg)** | `0.3729 s` | `0.4490 s` | `0.4470 s` |
| **T4 Tenant A return** | `0.0996 s` (`14,784` GPU hit) | `0.1564 s` (`14,784` cached) | `0.1618 s` (`14,784` cached) |
| **T5 Tenant B return** | `0.0990 s` (`14,784` GPU hit) | `0.1583 s` (`14,784` cached) | `0.1773 s` (`14,784` cached) |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | `0.3604 s` (`0` cached) | `0.4157 s` (`0` cached) | `0.4163 s` (`0` cached) |
| **Passkey recall** | `9/9` | `9/9` | `9/9` (`27/27` total) |
| **Decode throughput (`10–12`-tok completions)** | `181.5–262.6 tok/s` | `70.5–74.7 tok/s` | `71.6–77.9 tok/s` |
| **GPU VRAM (`1 GiB` KV arm, post-workload)** | `23,520 MiB` | `23,556 MiB` | `23,466 MiB` |
| **Unsalted `/v1/chat/completions`** | Not tested (no ZDR gate) | Not tested (no ZDR gate) | **`HTTP 400`** (`1.1 ms` stream / `1.8 ms` non-stream) |
