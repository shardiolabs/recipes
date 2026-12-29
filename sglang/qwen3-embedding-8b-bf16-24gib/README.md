# Qwen3-Embedding-8B BF16 on stock SGLang 1.0.1 (24–32 GiB tier, full 32k ctx, `api: embeddings`)

**High-throughput BF16 embedding recipe** (`131.8 inputs/s` at `32t × 64`, `4,494 tok/s` uncached batched at `512t × 16 C4`, `6,840 tok/s` at `8k × 1`, and `28,332 tok/s` on repeat RadixCache hits) serving official unquantized `Qwen/Qwen3-Embedding-8B` (`14.10 GiB`) at full `32,768` context with `0.9999` mean cosine parity vs. vLLM BF16 and Matryoshka `dimensions` support (`--json-model-override-args '{"is_matryoshka": true}'`).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-qwen3-embedding-8b-bf16-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/qwen3-embedding-8b-bf16-24gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/qwen3-embedding-8b-bf16-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-qwen3-embedding-8b-bf16-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, CUDA `13.2`; `--is-embedding` rendered by Keystone, `--chunked-prefill-size 8192`, `--json-model-override-args '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) @ `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` (`14.10 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `615.71.09`, CUDA `13.4`) |
| Target VRAM tier | **24–32 GiB** discrete (`21.74 GiB` idle / **`22.41 GiB`** sampled peak; `22.84 GiB` measured startup peak — see [24 GiB note](#24-gib-headroom--residency-notes)) |
| Context & concurrency | Full `32,768` context, `max_concurrent_requests: 32`, `4,700 MiB` BF16 KV, `chunked_prefill_size: 8192` |
| Residency & parking | `restart_only` (SGLang `1.0.1` `--is-embedding` `deep` park wake failed during live testing; see [notes](#24-gib-headroom--residency-notes)) |
| Startup | `133 s` |
| Quality & parity | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4672`); cosine parity vs. vLLM BF16: **`0.9999`** mean (`0.9998` min, `0.9999` max) |
| Measured | `2026-12-23` |

## Quickstart

```bash
# 1. Register SGLang 1.0.1
keystone engine add /path/to/sglang-venv --name sglang \
  --approve-option=--json-model-override-args

# 2. Deploy and start
keystone deploy model --file sglang/qwen3-embedding-8b-bf16-24gib/deployment.yaml
keystone start deployment qwen3-emb-8b-sglang-bf16-24gib --wait

# 3. Verify embeddings + Matryoshka truncation through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-emb-8b-sglang-bf16-24gib","input":["a quiet library","tall shelves of old books"],"dimensions":1024}'
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-23`). Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`24` actual) | `1` | `35.90` | **27.9** | 669 |
| `~32 tok` (`24` actual) | `16` | `182.22` | **87.8** | 2,107 |
| `~32 tok` (`24` actual) | `64` | `485.52` | **131.8** | **3,164** |
| `~512 tok` (`496` actual) | `1` | `146.58` | **6.8** | 3,384 |
| `~512 tok` (`496` actual) | `16` | `1,855.17` | **8.6** | 4,278 |
| `~512 tok` (`496` actual) | `64` | `7,685.83` | **8.3** | 4,130 |
| `~4,096 tok` (`3,952` actual) | `1` | `1,070.43` | **0.9** | 3,692 |
| `~4,096 tok` (`3,952` actual) | `4` | `3,153.02` | **1.3** | 5,014 |
| `~8,192 tok` (`7,921` actual) | `1` | `1,157.97` | **0.9** | **6,840** |
| `~8,192 tok` (`7,921` actual) | `4` | `6,592.53` | **0.6** | 4,806 |
| `~16,000 tok` (`15,427` actual) | `1` | `2,503.35` | **0.4** | 6,163 |
| `~31,000 tok` (`29,899` actual) | `1` | `5,806.97` | **0.2** | 5,149 |

### Concurrency (`~512` tokens/input)

> **Prefix-caching note:** In the `batch_size = 1` sweep below, `C4` replayed the 12 prompts already resident in SGLang's RadixAttention prefix cache from `C1` (100% cache hit → `28,332 tok/s`), and `C8`/`C16` saw ~50% repeat hits. Use the **`batch_size = 16`** rows (`4,208–4,494 tok/s`) and `C1` (`3,544 tok/s`) for **uncached** throughput comparisons.

| Batch size | Clients | Cache regime | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `C1` | Uncached | `7.1` | 3,544 | `146.5` | `149.3` | `0` |
| `1` | `C4` | Repeat RadixCache hits | `57.1` | 28,332 | `63.0` | `83.0` | `0` |
| `1` | `C8` | Mixed (~50% cached) | `14.3` | 7,110 | `660.7` | `907.2` | `0` |
| `1` | `C16` | Mixed (~50% cached) | `15.3` | 7,598 | `905.5` | `1,967.8` | `0` |
| `16` | `C1` | Uncached | `8.5` | 4,208 | `2,032.3` | `2,044.8` | `0` |
| `16` | `C4` | Uncached | **9.1** | **4,494** | `7,618.7` | `8,614.9` | `0` |
| `16` | `C8` | Uncached | `8.7` | 4,312 | `15,281.4` | `15,313.0` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`4096`-d, norm `0.9976`) | `cos 0.99995` (`base64` vs. separate `float` call; BF16 kernel variance below strict `0.999999` check) | PASS | PASS | `256`, `1024`, `4096` PASS (`prefix_cosine >= 0.99995`, requires `--json-model-override-args`) | `400 api_mismatch` | `400 invalid_request` |

## 24 GiB Headroom & Residency Notes

- **24 GiB vs. 32 GiB headroom:** On the 24 GB RTX 3090, `memory.request: 21000MiB` passed initial admission and ran cleanly at `21.74 GiB` idle / `22.41 GiB` peak, but Keystone recorded a `22.84 GiB` startup peak — slightly above the host's `22.1 GiB` managed limit (`over_limit` on subsequent restarts unless `context_length` is reduced to `16,384` with `memory.request: 19GiB` or the GPU has `32+ GiB`). If you need strict 24 GiB headroom with `deep` parking and full `32k` context, prefer [vllm/qwen3-embedding-8b-bf16-24gib](../../vllm/qwen3-embedding-8b-bf16-24gib/) (`19.41 GiB` peak VRAM, `21.76 GiB` startup).
- **Why `residency: restart_only`:** During live testing on `SGLang 1.0.1` (`--is-embedding`), `deep` park succeeded (`924–2,346 MiB` parked VRAM) but waking the parked embedding server failed. Use `residency: restart_only` on SGLang `1.0.1` embeddings, or use vLLM `0.35.0` where `deep` park and wake canary both passed.
- **Matryoshka `dimensions`:** Without `--json-model-override-args '{"is_matryoshka": true}'`, SGLang `1.0.1` rejects `dimensions` requests with `400 engine_rejected`. Passing that flag enables `dimensions: 256 / 1024 / 4096`. See the full [VRAM-tier comparison](../../comparisons/qwen3-embedding-8b-vram-tiers/).
