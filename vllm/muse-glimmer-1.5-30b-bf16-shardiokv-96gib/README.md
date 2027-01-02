# Muse-Glimmer-1.5-30B BF16 on vLLM 0.36.0 + Shardio KV v0.9.1 (96 GiB GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) at pinned revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (unquantized BF16, `55.49 GiB` source files per [`bench/keystone-startup.json`](bench/keystone-startup.json)) on stock **vLLM 0.36.0** with **Shardio KV v0.9.1** (`turboquant35` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/).

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow (if `shardiokv-0-9-1` is not yet installed on the host, `bundle setup` will pause after import; install the cache profile with `keystone cache install --bundle shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib` and `--confirm <CACHE_DIGEST>`, then re-run `bundle setup`):

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path vllm/muse-glimmer-1.5-30b-bf16-shardiokv-96gib --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the values printed by each preview/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle add shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib

# 1. Install stock vLLM 0.36.0 and Shardio KV v0.9.1
keystone engine install --bundle shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib
# keystone engine install --bundle shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib
# keystone cache install --bundle shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib --confirm <CACHE_DIGEST>

# 2. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib --activate
keystone bundle deploy shardio/vllm-muse-glimmer-1.5-30b-bf16-shardiokv-96gib \
  --variant linux-x86_64-96gib --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

### Zero Data Retention (`retention: zero`) override

Do not edit `deployment.yaml` inside an imported bundle directory (doing so invalidates `content.json`). To run in RAM-only Zero Data Retention mode, copy `deployment.yaml` to a standalone file, add `retention: zero`, set `cache.profile: shardiokv-0-9-1` and `cache.max_ttl_secs: 300`, and deploy via `keystone deploy model --file <your-zdr-deployment.yaml> --activate --wait`. Under `retention: zero`, every inference request must include a non-empty `cache_salt`; unsalted requests are rejected at Keystone's router with `HTTP 400 cache_salt_required`.

## Sizing & Architecture Notes

- **Why BF16 on stock vLLM 0.36.0:** The `NVFP4` checkpoint (`10be8b0a`) requires an unmerged `W4A16_NVFP4` embedding patch; unquantized `BF16` loads cleanly on unmodified stock `vLLM 0.36.0` on 96 GiB GPUs with zero remote code.
- **Shipped config vs. measured forced-eviction arm:** The shipped `deployment.yaml` sets `context_length: 32768`, `max_concurrent_requests: 4`, `memory.request: 72GiB`, and `memory.kv_cache: 12GiB` for practical serving headroom (unmeasured at `12 GiB` KV / `C4`). To force full GPU KV eviction (`cached_tokens = 0` on stock vLLM) across five intervening `14,419–14,919`-token tenants (`7` tenants total, `10` single-stream turns), the live benchmark below ran with `memory.request: 72GiB`, `memory.kv_cache: 1536MiB`, and `context_length: 16384` (recorded in [`bench/keystone-startup.json`](bench/keystone-startup.json), `73.25 GiB` Keystone startup allocation including `1.25 GiB` device startup headroom; `57,906 / 58,062 / 58,060 MiB` post-workload `nvidia-smi` VRAM).
- **Lossy `turboquant35` & decode impact:** Dense 30B BF16 decode is memory-bandwidth-bound, so Shardio KV v0.9.1's `PIECEWISE` CUDA graphs cost only `0.2 tok/s` (`26.7–26.9` → `26.5–26.8 tok/s`, `-0.6%` mean). Because `turboquant35` is a lossy KV codec, restored turns `T4`/`T5` generated different completion lengths than cold turns (`166→219` / `232→271` tokens) while still passing `10/10` passkey recall.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + stock `vLLM 0.36.0` + Shardio KV `v0.9.1` (`turboquant35`) under the `1536 MiB` KV / `16,384`-context forced-eviction override across seven tenants (`14,419–14,919` prompt tokens, `10` turns). Raw receipts: [`vllm-bf16-evict-baseline.json`](bench/vllm-bf16-evict-baseline.json), [`vllm-bf16-evict-skv-tq35.json`](bench/vllm-bf16-evict-skv-tq35.json), [`vllm-bf16-evict-skv-zdr.json`](bench/vllm-bf16-evict-skv-zdr.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Turn / Metric | Stock vLLM 0.36.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (avg)** | `3.3863 s` | `3.4296 s` (`+1.3%`) | `3.4428 s` (`+1.7%`) |
| **T4 Tenant A return (evicted)** | `3.4041 s` (`0` cached) | **`0.4554 s`** (`7.47×`, `14,400 / 14,419`) | **`0.5195 s`** (`6.55×`, `14,400 / 14,419`) |
| **T5 Tenant B return (evicted)** | `3.4129 s` (`0` cached) | **`0.4860 s`** (`7.02×`, `14,400 / 14,420`) | **`0.4868 s`** (`7.01×`, `14,400 / 14,420`) |
| **T4 / T5 End-to-End Total** | `9.5573 / 12.0758 s` | `8.6599 / 10.6772 s` | `8.7250 / 10.6802 s` |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | `5.4960 s` (`0` cached) | `3.4691 s` (`0` cached) | `3.4703 s` (`0` cached) |
| **Passkey recall** | `10/10` | `10/10` | `10/10` (`30/30` total) |
| **Decode throughput** | `26.7–26.9 tok/s` | `26.5–26.8 tok/s` | `26.5–26.8 tok/s` |
| **GPU VRAM (`1536 MiB` KV arm, post-workload)** | `57,906 MiB` | `58,062 MiB` | `58,060 MiB` |
| **Unsalted `/v1/chat/completions`** | Not tested (no ZDR gate) | Not tested (no ZDR gate) | **`HTTP 400`** (`0.8 ms` stream / `1.9 ms` non-stream) |
