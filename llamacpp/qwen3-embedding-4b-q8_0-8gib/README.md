# Qwen3-Embedding-4B Q8_0 on llama.cpp (8 GiB tier, near-lossless vs. BF16, `api: embeddings`)

**Near-lossless BF16 vector parity (`0.9995` mean cosine)** strictly inside an **8 GiB** GPU (`6.45 GiB` idle / **`6.53 GiB`** peak VRAM, `6.84 GiB` declared GPU reservation under Keystone's `7.00 GiB` / `7,168 MiB` default managed limit). Runs `2×8,192` `q8_0` KV slots at **`8,153 tok/s`** uncached (`512t×16 C4`) — and **`8,180 tok/s`** at `512t C8` (`2.1×` faster than 8B `Q8_0`'s `3,837 tok/s` at `512t C8`, on two-thirds the VRAM tier: 8 GiB vs. 12 GiB).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3-embedding-4b-q8_0-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3-embedding-4b-q8_0-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3-embedding-4b-q8_0-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3-embedding-4b-q8_0-8gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (`9835ebd`, CUDA SM86; `--embeddings`, `--flash-attn on`, `--pooling last`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-4B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) @ `f4602530db1d980e16da9d7d3a70294cf5c190be` (`Qwen3-Embedding-4B-Q8_0.gguf`, `3.99 GiB`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) |
| Target VRAM tier | **Strict 8 GiB** discrete (`6.45 GiB` idle / **`6.53 GiB`** peak; `7,000 MiB` / `6.84 GiB` declared GPU reservation) |
| Context & concurrency | `2×8,192` context (`q8_0` KV), `n_gpu_layers: all` |
| Residency | `restart_only` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4245`); **`0.9995`** mean cosine vs. BF16 (`min 0.9993`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--flash-attn --approve-option=--pooling
keystone deploy model --file llamacpp/qwen3-embedding-4b-q8_0-8gib/deployment.yaml
keystone start deployment qwen3-emb-4b-q8-8gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `23.37` | **42.8** | 1,156 |
| `~32 tok` (`27` actual) | `16` | `292.89` | **54.6** | 1,496 |
| `~32 tok` (`29` actual) | `64` | `1,108.59` | **57.7** | 1,665 |
| `~512 tok` (`500` actual) | `1` | `70.70` | **14.1** | 7,072 |
| `~512 tok` (`500` actual) | `16` | `1,103.24` | **14.5** | 7,257 |
| `~512 tok` (`501` actual) | `64` | `4,299.79` | **14.9** | 7,455 |
| `~4,096 tok` (`3,956` actual) | `1` | `591.23` | **1.7** | 6,691 |
| `~4,096 tok` (`3,956` actual) | `4` | `2,325.98` | **1.7** | 6,803 |
| `~8,192 tok` (`7,925` actual) | `1` | `1,536.13` | **0.7** | 5,159 |
| `~8,192 tok` (`7,925` actual) | `4` | `5,953.10` | **0.7** | 5,325 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `13.3` | 6,686 | `71.6` | `78.2` | `0` |
| `1` | `C4` | `16.2` | 8,154 | `237.1` | `258.3` | `0` |
| `1` | `C8` | `16.3` | 8,180 | `479.6` | `487.8` | `0` |
| `1` | `C16` | `16.5` | **8,319** | `958.5` | `963.4` | `0` |
| `16` | `C1` | `14.1` | 7,121 | `1,090.8` | `1,123.1` | `0` |
| `16` | `C4` | `16.2` | 8,153 | `3,844.5` | `4,008.8` | `0` |
| `16` | `C8` | `16.4` | 8,251 | `7,720.7` | `7,766.7` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`2560`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | Native `2560` PASS; truncated dims cleanly rejected (`400 invalid_request`) | `400 api_mismatch` | `400 invalid_request` |
