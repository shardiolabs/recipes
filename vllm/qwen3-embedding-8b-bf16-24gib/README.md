# Qwen3-Embedding-8B BF16 on stock vLLM 0.35.0 (24 GiB tier, full 32k ctx, `api: embeddings`)

**Official unquantized BF16 reference recipe** for **24 GiB+** discrete GPUs (`19.17 GiB` idle / `19.41 GiB` peak VRAM, `21.76 GiB` Keystone startup reservation). Serves full `32,768` context (`4,700 MiB` / `4.59 GiB` BF16 KV), `32` concurrent streams, Matryoshka `dimensions` truncation (`32`–`4096`), and verified **`deep` parking** (`476 MiB` parked, `23 s` auto-wake) on stock `vLLM 0.35.0`.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-qwen3-embedding-8b-bf16-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/qwen3-embedding-8b-bf16-24gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/qwen3-embedding-8b-bf16-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-qwen3-embedding-8b-bf16-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling` rendered by Keystone, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) @ `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` (`14.10 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `615.71.09`, CUDA `13.4`) |
| Target VRAM tier | **24 GiB+** discrete (`19.17 GiB` idle / **`19.41 GiB`** sampled peak; `21.76 GiB` Keystone startup reservation fits 24 GiB managed limit `~22.1–22.6 GiB`) |
| Context & concurrency | Full `32,768` context, `max_concurrent_requests: 32`, `4,700 MiB` BF16 KV (`1` full 32k context requires `4.5 GiB` BF16 KV) |
| Residency & parking | `deep`: parks down to **`476 MiB`** (`0.46 GiB`), auto-wakes on `POST /v1/embeddings` in **`23 s`** with Keystone wake canary PASS |
| Startup | `86 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4674`); gold BF16 reference (`1.0000` cosine) |
| Measured | `2026-12-23` |

## Quickstart

```bash
# 1. Register vLLM 0.35.0
keystone engine add /path/to/vllm-venv --name vllm \
  --approve-option=--hf-overrides

# 2. Deploy and start
keystone deploy model --file vllm/qwen3-embedding-8b-bf16-24gib/deployment.yaml
keystone start deployment qwen3-emb-8b-vllm-bf16-24gib --wait

# 3. Verify embeddings + Matryoshka truncation through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-emb-8b-vllm-bf16-24gib","input":["a quiet library","tall shelves of old books"],"dimensions":1024}'
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-23`). Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`24` actual) | `1` | `38.78` | **25.8** | 619 |
| `~32 tok` (`24` actual) | `16` | `175.83` | **91.0** | 2,184 |
| `~32 tok` (`24` actual) | `64` | `563.35` | **113.6** | 2,727 |
| `~512 tok` (`496` actual) | `1` | `141.55` | **7.1** | 3,504 |
| `~512 tok` (`496` actual) | `16` | `1,925.08` | **8.3** | 4,122 |
| `~512 tok` (`496` actual) | `64` | `7,740.93` | **8.3** | 4,101 |
| `~4,096 tok` (`3,952` actual) | `1` | `1,058.43` | **0.9** | 3,734 |
| `~4,096 tok` (`3,952` actual) | `4` | `3,213.93` | **1.2** | 4,919 |
| `~8,192 tok` (`7,921` actual) | `1` | `1,283.10` | **0.8** | 6,173 |
| `~8,192 tok` (`7,921` actual) | `4` | `4,443.69` | **0.9** | **7,130** |
| `~16,000 tok` (`15,427` actual) | `1` | `2,593.20` | **0.4** | 5,949 |
| `~31,000 tok` (`29,899` actual) | `1` | `5,734.76` | **0.2** | 5,214 |

### Concurrency (`~512` tokens/input)

> **Prefix-caching note:** In the `batch_size = 1` sweep below, `C4` replayed the 12 prompts already cached in vLLM's automatic prefix cache from `C1` (100% cache hit → `20,363 tok/s`), and `C8`/`C16` saw ~50% repeat hits. Use the **`batch_size = 16`** rows (`4,061–4,469 tok/s`) and `C1` (`3,558 tok/s`) for **uncached** throughput comparisons.

| Batch size | Clients | Cache regime | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `C1` | Uncached | `7.2` | 3,558 | `144.6` | `150.8` | `0` |
| `1` | `C4` | Repeat prefix-cache hits | `41.1` | 20,363 | `89.7` | `105.9` | `0` |
| `1` | `C8` | Mixed (~50% cached) | `13.7` | 6,811 | `545.9` | `800.9` | `0` |
| `1` | `C16` | Mixed (~50% cached) | `14.4` | 7,126 | `487.6` | `1,960.9` | `0` |
| `16` | `C1` | Uncached | `8.2` | 4,061 | `2,042.8` | `2,384.5` | `0` |
| `16` | `C4` | Uncached | **9.0** | **4,469** | `6,171.5` | `7,828.4` | `0` |
| `16` | `C8` | Uncached | `8.7` | 4,312 | `15,197.2` | `15,214.8` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`4096`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `1024`, `4096` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`476 MiB` parked, `23 s` wake) | `400 api_mismatch` | `400 invalid_request` |

## Sizing Floor Note

Unquantized BF16 (`14.10 GiB` weights) plus Keystone's 10% discrete weight margin (`1.41 GiB`) is `15.51 GiB` before KV cache or CUDA context, so BF16 cannot fit a 16 GiB discrete card under Keystone's default 1 GiB reserve. At full `32,768` context (`4.5 GiB` BF16 KV), `memory.request: 21000MiB` (`kv_cache: 4700MiB`) is the tightest clean fit on a 24 GiB card (`19.41 GiB` peak VRAM, `21.76 GiB` startup). For smaller GPUs, see the **8 GiB** and **12 GiB** recipes: [llamacpp/qwen3-embedding-8b-q4km-8gib](../../llamacpp/qwen3-embedding-8b-q4km-8gib/), [llamacpp/qwen3-embedding-8b-q8_0-12gib](../../llamacpp/qwen3-embedding-8b-q8_0-12gib/), [vllm/qwen3-embedding-8b-awq-12gib](../qwen3-embedding-8b-awq-12gib/), and the full [VRAM-tier comparison](../../comparisons/qwen3-embedding-8b-vram-tiers/).
