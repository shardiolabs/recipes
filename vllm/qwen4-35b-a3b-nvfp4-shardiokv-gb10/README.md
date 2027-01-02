# Qwen4-35B-A3B-NVFP4 on vLLM 0.35.0 + Shardio KV v0.9.0 (NVIDIA GB10)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Qwen4-35B-A3B-NVFP4) at pinned revision `beb441a3238ca0d713e3d51c920ff40e904ce6c9` (30 GDN + 10 QSA hybrid layers) on an unmodified, read-only **vLLM 0.35.0** environment with **Shardio KV v0.9.0** (`fp8` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

![Qwen4-35B-A3B-NVFP4 GB10 Benchmark (Dark)](bench/keystone-shardiokv-qwen4-benchmark-dark.png)

*Light (Fog) chart variant:* [bench/keystone-shardiokv-qwen4-benchmark-light.png](bench/keystone-shardiokv-qwen4-benchmark-light.png)

## Quickstart (Keystone >= 0.10.0)

Run the guided bundle flow (which walks through import, engine installation, cache installation, planning, and deployment with separate confirmations):

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path vllm/qwen4-35b-a3b-nvfp4-shardiokv-gb10 --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the digests printed by each preview/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle add shardio-vllm/shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10

# 1. Install (or register) vLLM 0.35.0 and Shardio KV v0.9.0
keystone engine install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10
# keystone engine install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10 --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10
# keystone cache install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10 --confirm <CACHE_DIGEST>

# 2. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10 --activate
keystone bundle deploy shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10 \
  --variant linux-aarch64-gb10 --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

### Zero Data Retention (`retention: zero`) override

Do not edit `deployment.yaml` inside an imported bundle directory (doing so invalidates `content.json`). To run in RAM-only Zero Data Retention mode, copy `deployment.yaml` to a standalone file, add `retention: zero`, set `cache.profile: shardiokv-0-9-0` and `cache.max_ttl_secs: 300`, and deploy via `keystone deploy model --file <your-zdr-deployment.yaml> --activate --wait`. Under `retention: zero`, every inference request must include a non-empty `cache_salt` (unsalted requests are refused at Keystone's router with `HTTP 400 cache_salt_required`).

## Sizing & Hybrid Alignment Notes

- **Why `--prefix-cache-retention-interval 2112` + `chunk_blocks: 1`:** Qwen4-35B-A3B combines 30 Gated DeltaNet (GDN) recurrent layers with 10 QSA attention layers. Setting `--enable-prefix-caching --prefix-cache-retention-interval 2112` alongside `chunk_blocks: 1` aligns vLLM's Mamba/GDN checkpoint stride with Shardio KV chunk boundaries so evicted prompts restore both attention KV and recurrent GDN state verbatim (`14,784 / 15,511` tokens = `95.3%` external prefix hit rate).
- **Shipped `kv_cache: 4GiB` vs. eviction-benchmark `704MiB`:** The shipped `deployment.yaml` sets `memory.kv_cache: 4GiB` (~166K FP8 KV tokens) for practical serving headroom on a 128 GiB unified GB10 host (`memory.request: 64GiB` plus ~8.3 GiB host RAM accounting for the 8 GiB Shardio KV pool and host-staged PLE tables). To deterministically force GPU KV eviction (`0.0%` GPU prefix cache hit rate) across three intervening `15,509–16,232`-token tenants, the benchmark below temporarily overrode `memory.kv_cache` to `704MiB` (`28,493` tokens); the `25,194 / 25,202 MiB` VRAM figures below come from that `704 MiB` run.

## Measured Live Results (NVIDIA GB10, 121.7 GiB Unified, 2026-12-31)

Measured with Keystone `v0.8.1` + stock vLLM `0.35.0` + Shardio KV `v0.9.0` (`6a7a141` data plane) under the `704 MiB` (`28,493`-token) eviction override across four tenants (`15,509–16,232` prompt tokens, `0.0%` GPU prefix cache hit rate confirmed in vLLM logs). Full receipt: [`bench/gb10-qwen4-35b-a3b-zdr-v090.json`](bench/gb10-qwen4-35b-a3b-zdr-v090.json).

| Turn / Metric | Stock vLLM 0.35.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (`T1–T3b` avg)** | `3.560 s` | **`3.410 s`** | **`3.483 s`** |
| **T4 Tenant A return (evicted)** | `3.241 s` | **`0.250 s`** (`13.0×`) | **`0.242 s`** (`13.4×`) |
| **T5 Tenant B return (evicted)** | `3.249 s` | **`0.247 s`** (`13.2×`) | **`0.242 s`** (`13.4×`) |
| **T4 / T5 End-to-End Total** | `3.582 / 3.533 s` | **`0.606 / 0.544 s`** | **`0.598 / 0.539 s`** (`6.0–6.6×`) |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | — | `3.376 s` (`0` cached) | `3.416 s` (`0` cached) |
| **Passkey recall** | `6/6` | `7/7` | `7/7` (`20/20` total) |
| **Decode throughput (`PIECEWISE` graphs)** | `37.4–38.8 tok/s` | `36.4–37.0 tok/s` | `36.6–37.1 tok/s` |
| **GPU VRAM (`704 MiB` KV arm, post-workload)** | `25,194 MiB` | `25,202 MiB` | `25,202 MiB` |
| **`shardiokv` RSS / `VmLck` / `VmSwap`** | — | `3.06 GiB / 0 / 0 kB` | **`3.29 GiB / 4.13 GiB / 0 kB`** |
| **Unsalted `/v1/chat/completions`** | Not tested (no ZDR gate) | Not tested (no ZDR gate) | **`HTTP 400`** (`0.6 ms` stream / `14.6 ms` non-stream) |
