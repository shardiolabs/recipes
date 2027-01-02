# Qwen4-35B-A3B NVFP4 on vLLM 0.35.0 + Shardio KV v0.9.1 (48 GiB+ Discrete GPU)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving [`shardiolabs/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Qwen4-35B-A3B-NVFP4) at pinned revision `beb441a3238ca0d713e3d51c920ff40e904ce6c9` (30 GDN + 10 QSA hybrid MoE layers, `43.69 GiB` source files per [`bench/keystone-startup.json`](bench/keystone-startup.json)) on stock **vLLM 0.35.0** with **Shardio KV v0.9.1** (`fp8` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). For non-ZDR deployments on 64+ GiB GPUs where single-stream decode speed matters most, also compare [`sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib`](../../sglang/qwen4-35b-a3b-nvfp4-shardiokv-64gib/), which keeps `155.3–171.0 tok/s` decode (`0.0793 s` on `T5` after `10.0163 s` on `T4`). This vLLM bundle is the **Zero Data Retention (`retention: zero`)** path with per-request `cache_salt` isolation.

## Quickstart (Keystone >= 0.8.1)

Run the guided bundle flow (if `shardiokv-0-9-1` is not yet installed on the host, `bundle setup` will pause after import; install the cache profile with `keystone cache install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-48gib` and `--confirm <CACHE_DIGEST>`, then re-run `bundle setup`):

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

## Sizing, Hybrid Alignment & GDN Qualification Notes

- **Why `--prefix-cache-retention-interval 2112` + `chunk_blocks: 1`:** Qwen4-35B-A3B combines 30 Gated DeltaNet (GDN) recurrent layers with 10 QSA attention layers. Setting `--prefix-cache-retention-interval 2112` alongside `chunk_blocks: 1` aligns vLLM's recurrent checkpoint stride with Shardio KV chunk boundaries so evicted prompts restore `14,784 / 14,819` tokens (`99.8%`).
- **GDN scope caveat (see `Qwen3.8-27B` failure):** While Qwen4 passed `8/8` passkey checks in both Standard and ZDR arms here (and `20/20` on GB10 in [`vllm/qwen4-35b-a3b-nvfp4-shardiokv-gb10`](../qwen4-35b-a3b-nvfp4-shardiokv-gb10/)), the Wave 1 evidence here covers two restored turns (`T4`/`T5`) per arm with short (`10–11`-token) completions. On `Qwen3.8-27B` (a different 48-GDN hybrid), the same `shardiokv_vllm` connector corrupted `T4`/`T5` GDN restores and was held back (see the [Wave 1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/#model-3--qwen38-27b-48-gdn--16-attention-dense-hybrid)). Validate longer multi-turn completions on your own workload before wide rollout.
- **Shipped config vs. measured forced-eviction arm:** The shipped `deployment.yaml` sets `memory.request: 36GiB` and `memory.kv_cache: 4GiB` (`max_concurrent_requests: 2`, unmeasured at `4 GiB` KV / `C2`). Keystone adds `1.25 GiB` device startup headroom above `memory.request` (`37.25 GiB` startup device reservation; [`bench/keystone-startup.json`](bench/keystone-startup.json) records `34.40 GiB` peak host RAM including host-staged PLE tables and the 8 GiB Shardio KV pool, fitting on 48 GiB+ discrete GPUs with >= 48 GiB host RAM). To force GPU KV eviction (`cached_tokens = 0` on stock vLLM) across three intervening `14,817–15,276`-token tenants (`5` tenants total, `8` single-stream turns), the live benchmark below overrode `memory.kv_cache` to `704MiB` (`26,398 / 26,426 MiB` post-workload `nvidia-smi` VRAM).
- **Observed `T4` vs `T5` & decode trade-off:** On the first restored turn (`T4`), TTFT was slower than stock vLLM (`0.8169 s` Std / `0.9121 s` ZDR vs `0.5380 s` baseline); on the second restored turn (`T5`), TTFT dropped to `0.2312 s` (`2.25×`) Std and `0.2340 s` (`2.22×`) ZDR. Single-stream decode dropped from `153.1–160.2 tok/s` (stock) to `64.8–70.2 tok/s` (Standard) and `50.8–60.7 tok/s` (ZDR) across these `10–11`-token completions because `shardiokv_vllm` disables full CUDA graph capture via `requires_piecewise_for_cudagraph()`. On GB10 (`vllm/qwen4-35b-a3b-nvfp4-shardiokv-gb10`), the same configuration moved decode from `37.4–38.8` to `36.4–37.0` (Std) / `36.6–37.1 tok/s` (ZDR).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + stock `vLLM 0.35.0` + Shardio KV `v0.9.1` (`fp8`) under the `704 MiB` KV forced-eviction override across five tenants (`14,817–15,276` prompt tokens, `8` turns, `10–11`-token completions). Raw receipts: [`vllm-baseline.json`](bench/vllm-baseline.json), [`vllm-shardiokv-fp8.json`](bench/vllm-shardiokv-fp8.json), [`vllm-shardiokv-zdr.json`](bench/vllm-shardiokv-zdr.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Turn / Metric | Stock vLLM 0.35.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (avg)** | `0.8455 s` | `0.8181 s` | `0.7640 s` |
| **T4 Tenant A return (evicted)** | `0.5380 s` (`0` cached) | `0.8169 s` (`0.66×`, `14,784 / 14,817`) | `0.9121 s` (`0.59×`, `14,784 / 14,817`) |
| **T5 Tenant B return (evicted)** | `0.5194 s` (`0` cached) | **`0.2312 s`** (`2.25×`, `14,784 / 14,819`) | **`0.2340 s`** (`2.22×`, `14,784 / 14,819`) |
| **T4 / T5 End-to-End Total** | `0.5946 / 0.5824 s` | `0.9502 / 0.3793 s` | `1.0894 / 0.4049 s` |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | `0.5189 s` (`0` cached) | `0.6763 s` (`0` cached) | `0.7608 s` (`0` cached) |
| **Passkey recall** | `8/8` | `8/8` | `8/8` (`24/24` total) |
| **Decode throughput (`10–11`-tok completions)** | `153.1–160.2 tok/s` | `64.8–70.2 tok/s` | `50.8–60.7 tok/s` |
| **GPU VRAM (`704 MiB` KV arm, post-workload)** | `26,398 MiB` | `26,426 MiB` | `26,426 MiB` |
| **Unsalted `/v1/chat/completions`** | Not tested (no ZDR gate) | Not tested (no ZDR gate) | **`HTTP 400`** (`1.3 ms` stream / `2.1 ms` non-stream) |
