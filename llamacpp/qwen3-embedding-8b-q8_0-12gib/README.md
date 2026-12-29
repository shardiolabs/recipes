# Qwen3-Embedding-8B Q8_0 on llama.cpp 1.2.0-dev (12 GiB tier, `api: embeddings`)

**Near-lossless 12 GiB embedding recipe** (`10.24 GiB` idle / `10.34 GiB` peak VRAM, `13 s` start). Runs official `Qwen/Qwen3-Embedding-8B-GGUF` `Q8_0` (`7.49 GiB`) through Keystone `0.6.0` on `POST /v1/embeddings` with **`0.9996` mean cosine similarity** (`0.9994` min) against unquantized BF16 and `8/8` (`MRR 1.0`) retrieval accuracy.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3-embedding-8b-q8_0-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3-embedding-8b-q8_0-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3-embedding-8b-q8_0-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3-embedding-8b-q8_0-12gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (commit `d5a0235`, built with CUDA SM86; `--embeddings` rendered by Keystone, `--flash-attn on --pooling last`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-8B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF) @ `69d0e58a13e463cd99a9b83e3f5fee7c10265fab` (`Qwen3-Embedding-8B-Q8_0.gguf`, `7.49 GiB`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `615.71.09`, CUDA `13.4`) |
| Target VRAM tier | **12 GiB** discrete (`10.24 GiB` idle / **`10.34 GiB`** sampled peak; `10,800 MiB` declared GPU reservation fits under Keystone standalone's `~11,264 MiB` managed limit on 12 GiB cards) |
| Context & concurrency | `8,192` context (`2×8k`, `q8_0` KV), `max_concurrent_requests: 2`, `residency: restart_only`, `lmcache: off` |
| Native dimension | `4096` (llama.cpp returns native `4096`-d vectors; Keystone refuses non-native `dimensions` requests with `400 invalid_request`) |
| Startup | `13 s` |
| Quality & parity | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4671`); cosine parity vs. vLLM BF16: **`0.9996`** mean (`0.9994` min, `0.9997` max) |
| Measured | `2026-12-23` |

## Quickstart

```bash
# 1. Register llama.cpp built with CUDA
keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--flash-attn \
  --approve-option=--pooling

# 2. Deploy and start
keystone deploy model --file llamacpp/qwen3-embedding-8b-q8_0-12gib/deployment.yaml
keystone start deployment qwen3-emb-8b-q8-12gib --wait

# 3. Verify embeddings through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-emb-8b-q8-12gib","input":["a quiet library","tall shelves of old books"]}'
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-23`). Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`24` actual) | `1` | `28.85` | **34.7** | 832 |
| `~32 tok` (`24` actual) | `16` | `391.25` | **40.9** | 982 |
| `~32 tok` (`24` actual) | `64` | `1,543.50` | **41.5** | 995 |
| `~512 tok` (`496` actual) | `1` | `129.91` | **7.7** | 3,818 |
| `~512 tok` (`496` actual) | `16` | `2,098.20` | **7.6** | 3,782 |
| `~512 tok` (`496` actual) | `64` | `8,382.10` | **7.6** | 3,787 |
| `~4,096 tok` (`3,952` actual) | `1` | `982.09` | **1.0** | 4,024 |
| `~4,096 tok` (`3,952` actual) | `4` | `3,931.74` | **1.0** | 4,021 |
| `~8,192 tok` (`7,921` actual) | `1` | `2,658.25` | **0.4** | 2,980 |
| `~8,192 tok` (`7,921` actual) | `4` | `10,639.94` | **0.4** | 2,978 |

### Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `7.1` | 3,532 | `135.7` | `138.8` | `0` |
| `1` | `C4` | `7.7` | 3,835 | `506.5` | `516.8` | `0` |
| `1` | `C8` | `7.7` | 3,837 | `1,025.0` | `1,027.8` | `0` |
| `1` | `C16` | `7.7` | 3,833 | `2,056.0` | `2,069.0` | `0` |
| `16` | `C1` | `7.1` | 3,531 | `2,179.3` | `2,256.3` | `0` |
| `16` | `C4` | `7.7` | 3,796 | `8,256.6` | `8,391.3` | `0` |
| `16` | `C8` | `7.7` | 3,801 | `16,584.1` | `16,623.7` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`4096`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `4096` PASS; `256`/`1024` rejected `400 invalid_request` | `400 api_mismatch` | `400 invalid_request` |

## Choosing Between 12 GiB Recipes

- Choose **this `llama.cpp Q8_0` recipe** when vector fidelity matters most: `0.9996` mean cosine vs. BF16 (essentially identical retrieval margin `0.4671` vs. BF16's `0.4674`) and `13 s` startup.
- Choose [vllm/qwen3-embedding-8b-awq-12gib](../../vllm/qwen3-embedding-8b-awq-12gib/) when you want `16k` context, Matryoshka `dimensions` truncation (`256`–`4096`), `deep` parking (`432 MiB` parked), and higher short-text / batched throughput (`119.7` vs. `41.5 inp/s` at `32t × 64`; `4,401` vs. `3,796 tok/s` uncached at `512t × 16 C4`), at a `0.9729` cosine parity tradeoff. See the full [VRAM-tier comparison](../../comparisons/qwen3-embedding-8b-vram-tiers/).
