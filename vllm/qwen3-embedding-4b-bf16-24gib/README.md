# Qwen3-Embedding-4B BF16 on stock vLLM 0.35.0 (24 GiB tier, full 32k ctx, `api: embeddings`)

**Official unquantized BF16 reference recipe** for **24 GiB+** discrete GPUs (`12.64 GiB` idle / **`12.87 GiB`** peak VRAM, `14.92 GiB` Keystone startup reservation). Serves full `32,768` context (`4,700 MiB` / `4.59 GiB` BF16 KV), `32` concurrent streams, Matryoshka `dimensions` truncation (`32`–`2560`), and verified **`deep` parking** (`497 MiB` parked, `15 s` auto-wake) on stock `vLLM 0.35.0`.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-qwen3-embedding-4b-bf16-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/qwen3-embedding-4b-bf16-24gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/qwen3-embedding-4b-bf16-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-qwen3-embedding-4b-bf16-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling` rendered by Keystone, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) @ `5cf2132abc99cad020ac570b19d031efec650f2b` (`7.49 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) |
| Target VRAM tier | **24 GiB+** discrete (`12.64 GiB` idle / **`12.87 GiB`** sampled peak; `14.92 GiB` / `15,280 MiB` Keystone startup reservation fits `~22.08 GiB` 24 GiB managed limit; exceeds a 16 GiB card's `~14.71 GiB` default 8%-reserve limit by `214 MiB`) |
| Context & concurrency | Full `32,768` context, `max_concurrent_requests: 32`, `4,700 MiB` BF16 KV (`36` layers × `8` KV heads × `128` dim = `4.50 GiB` for one full 32k sequence) |
| Residency & parking | `deep`: parks down to **`497 MiB`** (`0.49 GiB`), auto-wakes on `POST /v1/embeddings` in **`15 s`** (HTTP `200`) |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4237`); gold BF16 reference (`1.0000` cosine) |
| Measured | `2026-12-26` |

## Quickstart

```bash
# 1. Register vLLM 0.35.0
keystone engine add /path/to/vllm-venv --name vllm \
  --approve-option=--hf-overrides

# 2. Deploy and start
keystone deploy model --file vllm/qwen3-embedding-4b-bf16-24gib/deployment.yaml
keystone start deployment qwen3-emb-4b-vllm-bf16-24gib --wait

# 3. Verify embeddings + Matryoshka truncation through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-emb-4b-vllm-bf16-24gib","input":["a quiet library","tall shelves of old books"],"dimensions":1024}'
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `25.56` | **39.1** | 1,056 |
| `~32 tok` (`27` actual) | `16` | `125.20` | **127.8** | 3,498 |
| `~32 tok` (`29` actual) | `64` | `392.50` | **163.1** | 4,703 |
| `~512 tok` (`500` actual) | `1` | `77.09` | **13.0** | 6,486 |
| `~512 tok` (`500` actual) | `16` | `1,017.05` | **15.7** | 7,872 |
| `~512 tok` (`501` actual) | `64` | `3,878.37` | **16.5** | 8,265 |
| `~4,096 tok` (`3,956` actual) | `1` | `553.79` | **1.8** | 7,144 |
| `~4,096 tok` (`3,956` actual) | `4` | `2,182.18` | **1.8** | 7,252 |
| `~8,192 tok` (`7,925` actual) | `1` | `1,248.10` | **0.8** | 6,350 |
| `~8,192 tok` (`7,925` actual) | `4` | `4,883.49` | **0.8** | 6,491 |
| `~16,000 tok` (`15,431` actual) | `1` | `2,990.45` | **0.3** | 5,160 |
| `~31,000 tok` (`29,903` actual) | `1` | `7,770.19` | **0.1** | 3,848 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `12.4` | 6,214 | `79.4` | `81.5` | `0` |
| `1` | `C4` | `15.0` | 7,534 | `257.8` | `280.2` | `0` |
| `1` | `C8` | `16.7` | 8,392 | `458.7` | `542.8` | `0` |
| `1` | `C16` | `17.2` | 8,675 | `922.8` | `1,004.7` | `0` |
| `16` | `C1` | `15.3` | 7,733 | `1,034.5` | `1,044.1` | `0` |
| `16` | `C4` | `17.3` | 8,727 | `3,689.9` | `3,863.4` | `0` |
| `16` | `C8` | `17.4` | **8,780** | `7,167.8` | `7,407.0` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`2560`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `1024`, `2560` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`497 MiB` parked, `15 s` wake) | `400 api_mismatch` | `400 invalid_request` |

## Sizing Floor Note

At full `32,768` context (`4.50 GiB` BF16 KV on top of `7.49 GiB` BF16 weights), `memory.request: 14000MiB` (`kv_cache: 4700MiB`) produces a `14.92 GiB` (`15,280 MiB`) Keystone startup reservation (`12.87 GiB` physical peak). That fits **24 GiB** GPUs (`~22.08 GiB` default managed limit) with `>7 GiB` of headroom, whereas it exceeds a 16 GiB GPU's default 8%-reserve managed limit (`~14.71 GiB` / `15,066 MiB`) by `214 MiB`. For **16 GiB** cards in unquantized BF16 (`16k` ctx, `10.64 GiB` peak, `12.19 GiB` startup), use [vllm/qwen3-embedding-4b-bf16-16gib](../qwen3-embedding-4b-bf16-16gib/). For **6–12 GiB** cards, see [llamacpp/qwen3-embedding-4b-q4km-6gib](../../llamacpp/qwen3-embedding-4b-q4km-6gib/), [llamacpp/qwen3-embedding-4b-q8_0-8gib](../../llamacpp/qwen3-embedding-4b-q8_0-8gib/), [vllm/qwen3-embedding-4b-awq-12gib](../qwen3-embedding-4b-awq-12gib/), and the full [VRAM-tier comparison](../../comparisons/qwen3-embedding-4b-vram-tiers/).
