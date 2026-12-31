# Qwen4-35B-A3B-NVFP4 on vLLM 0.35.0 + Shardio KV v0.9.0 (NVIDIA GB10)

Three-part **Keystone `schema_version: 2` bundle** (**Model + Engine + Cache**) serving `shardiolabs/Qwen4-35B-A3B-NVFP4` (30 GDN + 10 QSA hybrid layers) on an unmodified, read-only **vLLM 0.35.0** environment with **Shardio KV v0.9.0** (`fp8` codec, `8 GiB` host RAM pool) injected via Keystone's sealed `sys.path` connector mount.

For Zero Data Retention deployments, add `retention: zero` and `cache.max_ttl_secs: 300` (all requests then require a non-empty `cache_salt`; unsalted requests are refused at Keystone's router with `HTTP 400 cache_salt_required`).

![Qwen4-35B-A3B-NVFP4 GB10 Benchmark (Dark)](bench/keystone-shardiokv-qwen4-benchmark-dark.png)

## Why `--prefix-cache-retention-interval 2112` + `chunk_blocks: 1`

Qwen4-35B-A3B combines 30 Gated DeltaNet (GDN) recurrent layers with 10 QSA attention layers. Setting `--enable-prefix-caching --prefix-cache-retention-interval 2112` alongside `chunk_blocks: 1` aligns vLLM's Mamba/GDN checkpoint stride with Shardio KV chunk boundaries so evicted prompts restore both attention KV and recurrent GDN state verbatim (`14,784 / 15,511` tokens = `95.3%` external prefix hit rate).

## Measured Live Results (NVIDIA GB10, 121.7 GiB Unified, 2026-12-31)

Measured with Keystone `v0.8.1` + vLLM `0.35.0` + Shardio KV `v0.9.0` (`6a7a141` data plane) under a constrained `704 MiB` GPU KV cache budget (`28,493` tokens) so three intervening 15.5K-token prompts deterministically evict earlier tenants (`0.0%` GPU prefix cache hit rate confirmed in vLLM metrics). Full receipt: [`bench/gb10-qwen4-35b-a3b-zdr-v090.json`](bench/gb10-qwen4-35b-a3b-zdr-v090.json).

| Turn / Metric | Stock vLLM 0.35.0 | Shardio KV Standard | Shardio KV ZDR (`retention: zero`) |
| :--- | ---: | ---: | ---: |
| **Cold prefill + save (`T1–T3b` avg)** | `3.560 s` | **`3.410 s`** | **`3.483 s`** |
| **T4 Tenant A return (evicted)** | `3.241 s` | **`0.250 s`** (`13.0×`) | **`0.242 s`** (`13.4×`) |
| **T5 Tenant B return (evicted)** | `3.249 s` | **`0.247 s`** (`13.2×`) | **`0.242 s`** (`13.4×`) |
| **T4 / T5 End-to-End Total** | `3.582 / 3.533 s` | **`0.606 / 0.544 s`** | **`0.598 / 0.539 s`** (`6.0–6.6×`) |
| **T6 Cross-salt (Tenant D w/ A's prompt)** | — | `3.376 s` (`0` cached) | `3.416 s` (`0` cached) |
| **Passkey recall** | `6/6` | `7/7` | `7/7` (`20/20` total) |
| **Decode throughput (`PIECEWISE` graphs)** | `37.4–38.8 tok/s` | `36.4–37.0 tok/s` | `36.6–37.1 tok/s` |
| **GPU VRAM (post-workload)** | `25,194 MiB` | `25,202 MiB` | `25,202 MiB` |
| **`shardiokv` RSS / `VmLck` / `VmSwap`** | — | `3.06 GiB / 0 / 0 kB` | **`3.29 GiB / 4.13 GiB / 0 kB`** |
| **Unsalted `/v1/chat/completions`** | Allowed | Allowed | **`HTTP 400`** (`0.6 ms`) |

## Install & Deploy with Keystone >= 0.8.1

```bash
keystone registry add recipes https://github.com/shardiolabs/recipes
keystone cache install --bundle shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10
keystone bundle plan shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10
keystone bundle deploy shardio/vllm-qwen4-35b-a3b-nvfp4-shardiokv-gb10
```
