# Qwen4-35B-A3B NVFP4 on vLLM 0.35.0 + Shardio KV v0.9.1 (48 GiB+ Discrete GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Qwen4-35B-A3B-NVFP4) at pinned revision `beb441a3238ca0d713e3d51c920ff40e904ce6c9` (30 GDN + 10 QSA hybrid MoE layers, `43.69 GiB` on disk with host-staged PLE tables) on stock **vLLM 0.35.0** with **Shardio KV v0.9.1** (`fp8` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). For non-ZDR deployments on 64+ GiB GPUs where single-stream decode speed matters most, also compare [`sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib`](../../sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib/), which preserves `FULL` CUDA graphs (`169.5 tok/s` + `79 ms` warm TTFT). This vLLM bundle is the **Zero Data Retention (`retention: zero`)** path with per-request `cache_salt` isolation.

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git \
  --path vllm/qwen4-35b-a3b-nvfp4-shardiokv-48gib --activate --wait
```

Or run each step explicitly (replace `<ENGINE_DIGEST>`, `<CACHE_DIGEST>`, `<ENGINE_PROFILE>`, and `<DEPLOY_DIGEST>` with the values printed by each preview/plan step):

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle add shardio-vllm/shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib

# 1. Install stock vLLM 0.35.0 and Shardio KV v0.9.1
keystone engine install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib
# keystone engine install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib --confirm <ENGINE_DIGEST>
keystone cache install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib
# keystone cache install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib --confirm <CACHE_DIGEST>

# 2. Plan and deploy with the bound cache confirmation digest
keystone bundle plan shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib --activate
keystone bundle deploy shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib \
  --variant linux-x86_64-48gib --engine <ENGINE_PROFILE> --confirm <DEPLOY_DIGEST> --activate --wait
```

### Zero Data Retention (`retention: zero`) override

Do not edit `deployment.yaml` inside an imported bundle directory (doing so invalidates `content.json`). To run in RAM-only Zero Data Retention mode, copy `deployment.yaml` to a standalone file, add `retention: zero`, set `cache.profile: shardiokv-0-9-1` and `cache.max_ttl_secs: 300`, and deploy via `keystone deploy model --file <your-zdr-deployment.yaml> --activate --wait`. Under `retention: zero`, every inference request must include a non-empty `cache_salt`; unsalted requests are rejected at Keystone's router with `HTTP 400 cache_salt_required`.

## Sizing & Hybrid Alignment Notes

- **Why `--prefix-cache-retention-interval 2112` + `chunk_blocks: 1`:** Qwen4-35B-A3B combines 30 Gated DeltaNet (GDN) recurrent layers with 10 QSA attention layers. Setting `--prefix-cache-retention-interval 2112` alongside `chunk_blocks: 1` aligns vLLM's recurrent checkpoint stride with Shardio KV chunk boundaries so evicted prompts restore `14,784 / 14,819` tokens (`99.8%`) verbatim with `8/8` passkey recall.
- **Shipped `kv_cache: 4GiB` vs. eviction-benchmark `704MiB`:** The shipped `deployment.yaml` sets `memory.request: 36GiB` and `memory.kv_cache: 4GiB` (Keystone measured `37.25 GiB` startup GPU + `34.40 GiB` peak host RAM including host-staged PLE tables and the 8 GiB Shardio KV pool, fitting cleanly on 48 GiB+ discrete GPUs with >= 48 GiB host RAM). To force GPU KV eviction (`cached_tokens = 0` on stock vLLM) across three intervening `14,817–15,276`-token tenants, the benchmark below temporarily overrode `memory.kv_cache` to `704MiB`; the `26,398 / 26,426 MiB` VRAM figures come from that `704 MiB` arm.
- **`PIECEWISE` CUDA graph decode trade-off on high-bandwidth Blackwell:** Shardio KV v0.9.1's layer-wise async connector sets `requires_piecewise_for_cudagraph() = True` on vLLM so every layer synchronizes before attention reads restored KV. On a 3B-active MoE on `1.8 TB/s` RTX PRO 6000 Blackwell, `PIECEWISE` graphs trade single-stream decode from `153.1–160.2 tok/s` (`FULL`) to `64.8–70.2 tok/s` (Standard) / `50.8–60.7 tok/s` (ZDR). On slower-bandwidth GPUs such as GB10 (`~37 tok/s`), the delta is `-1.5%`; on 1.8 TB/s Blackwell, use SGLang HiCache L3 when ZDR per-request salt isolation is not required.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Measured through Keystone `v0.9.0` + stock `vLLM 0.35.0` + Shardio KV `v0.9.1` (`fp8`) under the `704 MiB` forced-eviction override across five tenants (`14,817–15,276` prompt tokens). Raw receipts: [`vllm-baseline.json`](bench/vllm-baseline.json), [`vllm-shardiokv-fp8.json`](bench/vllm-shardiokv-fp8.json), [`vllm-shardiokv-zdr.json`](bench/vllm-shardiokv-zdr.json).

| Turn / Metric | Stock vLLM 0.35.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (avg)** | `0.8455 s` | `0.8181 s` | `0.7640 s` |
| **T4 Tenant A return (evicted)** | `0.5380 s` (`0` cached) | `0.8169 s` (`14,784 / 14,817`, first pool warm-up) | `0.9121 s` (`14,784 / 14,817`, first pool warm-up) |
| **T5 Tenant B return (evicted)** | `0.5194 s` (`0` cached) | **`0.2312 s`** (`2.25×`, `14,784 / 14,819`) | **`0.2340 s`** (`2.22×`, `14,784 / 14,819`) |
| **T4 / T5 End-to-End Total** | `0.5946 / 0.5824 s` | `0.9502 / 0.3793 s` | `1.0894 / 0.4049 s` |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | `0.5189 s` (`0` cached) | `0.6763 s` (`0` cached) | `0.7608 s` (`0` cached) |
| **Passkey recall** | `8/8` | `8/8` | `8/8` (`24/24` total) |
| **Decode throughput** | `153.1–160.2 tok/s` (`FULL`) | `64.8–70.2 tok/s` (`PIECEWISE`) | `50.8–60.7 tok/s` (`PIECEWISE`) |
| **GPU VRAM (`704 MiB` KV arm, post-workload)** | `26,398 MiB` | `26,426 MiB` | `26,426 MiB` |
| **Unsalted `/v1/chat/completions`** | Not tested (no ZDR gate) | Not tested (no ZDR gate) | **`HTTP 400`** (`1.3 ms` stream / `2.1 ms` non-stream) |
