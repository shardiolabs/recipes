# Qwen3-Embedding-8B Q4_K_M on llama.cpp 1.2.0-dev (8 GiB tier, `api: embeddings`)

**Smallest-card official-GGUF embedding recipe** for **8 GiB** discrete GPUs (`6.50 GiB` idle / `6.61 GiB` peak VRAM, `5 s` warm start). Runs official `Qwen/Qwen3-Embedding-8B-GGUF` `Q4_K_M` (`4.36 GiB`) through Keystone `0.6.0` on `POST /v1/embeddings` with `0.9903` mean cosine similarity against unquantized BF16 and `8/8` (`MRR 1.0`) retrieval accuracy.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3-embedding-8b-q4km-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3-embedding-8b-q4km-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3-embedding-8b-q4km-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3-embedding-8b-q4km-8gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (commit `d5a0235`, built with CUDA SM86; `--embeddings` rendered by Keystone, `--flash-attn on --pooling last`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-8B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF) @ `69d0e58a13e463cd99a9b83e3f5fee7c10265fab` (`Qwen3-Embedding-8B-Q4_K_M.gguf`, `4.36 GiB`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `615.71.09`, CUDA `13.4`) |
| Target VRAM tier | **8 GiB** discrete (`6.50 GiB` idle / **`6.61 GiB`** sampled peak; `6,900 MiB` declared GPU reservation fits under Keystone standalone's `7,168 MiB` managed limit on 8 GiB cards) |
| Context & concurrency | `8,192` context (`1×8k`, `q8_0` KV), `max_concurrent_requests: 1`, `residency: restart_only`, `lmcache: off` |
| Native dimension | `4096` (llama.cpp returns native `4096`-d vectors; Keystone refuses non-native `dimensions` requests with `400 invalid_request`) |
| Startup | `5 s` warm start |
| Quality & parity | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4566`); cosine parity vs. vLLM BF16: **`0.9903`** mean (`0.9864` min, `0.9925` max) |
| Measured | `2026-12-23` |

## Quickstart

```bash
# 1. Register llama.cpp built with CUDA
keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--flash-attn \
  --approve-option=--pooling

# 2. Deploy and start
keystone deploy model --file llamacpp/qwen3-embedding-8b-q4km-8gib/deployment.yaml
keystone start deployment qwen3-emb-8b-q4km-8gib --wait

# 3. Verify embeddings through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-emb-8b-q4km-8gib","input":["a quiet library","tall shelves of old books"]}'
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-23`). Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`24` actual) | `1` | `21.43` | **46.7** | 1,120 |
| `~32 tok` (`24` actual) | `16` | `336.53` | **47.5** | 1,141 |
| `~32 tok` (`24` actual) | `64` | `1,455.85` | **44.0** | 1,055 |
| `~512 tok` (`496` actual) | `1` | `138.56` | **7.2** | 3,580 |
| `~512 tok` (`496` actual) | `16` | `2,129.29` | **7.5** | 3,727 |
| `~512 tok` (`496` actual) | `64` | `8,582.84` | **7.5** | 3,699 |
| `~4,096 tok` (`3,952` actual) | `1` | `1,060.86` | **0.9** | 3,725 |
| `~4,096 tok` (`3,952` actual) | `4` | `4,375.27` | **0.9** | 3,613 |
| `~8,192 tok` (`7,921` actual) | `1` | `2,812.10` | **0.4** | 2,817 |
| `~8,192 tok` (`7,921` actual) | `4` | `11,229.78` | **0.4** | 2,821 |

### Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `7.2` | 3,563 | `135.6` | `140.7` | `0` |
| `1` | `C4` | `7.3` | 3,597 | `544.3` | `549.0` | `0` |
| `1` | `C8` | `7.3` | 3,600 | `1,093.3` | `1,099.9` | `0` |
| `1` | `C16` | `7.0` | 3,474 | `2,175.7` | `2,483.0` | `0` |
| `16` | `C1` | `7.1` | 3,536 | `2,193.5` | `2,205.3` | `0` |
| `16` | `C4` | `7.3` | 3,606 | `8,714.3` | `8,809.1` | `0` |
| `16` | `C8` | `7.3` | 3,615 | `17,471.8` | `17,529.0` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`4096`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `4096` PASS; `256`/`1024` rejected `400 invalid_request` | `400 api_mismatch` | `400 invalid_request` |

## Tier Notes

- **Why `1×8k` instead of `2×8k`:** Measuring `2×8k` `q8_0` KV with `Q4_K_M` used `7.10 GiB` (`7,270 MiB`) idle / `7.21 GiB` (`7,383 MiB`) peak VRAM — `~215 MiB` over Keystone standalone's default `7,168 MiB` (`7.00 GiB`) managed limit on 8 GiB cards. Dropping to `1×8k` brought peak VRAM to `6.61 GiB` (`6,770 MiB`, covered by the `6,900 MiB` declared GPU reservation) while keeping full 8k context.
- **Need higher precision or Matryoshka truncation?** See [llamacpp/qwen3-embedding-8b-q8_0-12gib](../qwen3-embedding-8b-q8_0-12gib/) (`0.9996` cosine vs. BF16, 12 GiB tier), [vllm/qwen3-embedding-8b-awq-12gib](../../vllm/qwen3-embedding-8b-awq-12gib/) (MRL + `deep` park on 8–12 GiB), [vllm/qwen3-embedding-8b-bf16-24gib](../../vllm/qwen3-embedding-8b-bf16-24gib/) (unquantized BF16 on 24 GiB), or the full [VRAM-tier comparison](../../comparisons/qwen3-embedding-8b-vram-tiers/).
