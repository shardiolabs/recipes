# Qwen3-Embedding-4B Q4_K_M on llama.cpp (6 GiB tier, `api: embeddings`)

**Strict 6 GiB discrete GPU floor** with `2×8,192` `q8_0` KV (`4.79 GiB` idle / **`4.87 GiB`** peak VRAM, `4.98 GiB` declared GPU reservation under Keystone's `5.00 GiB` / `5,120 MiB` default 6 GiB managed limit). Holds **`0.9857`** mean cosine vs. BF16 (`+0.0252` higher than 4-bit AWQ) and `8/8` (`MRR 1.0`) retrieval at **`7,681 tok/s`** uncached (`512t×16 C4`).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3-embedding-4b-q4km-6gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3-embedding-4b-q4km-6gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3-embedding-4b-q4km-6gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3-embedding-4b-q4km-6gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (`9835ebd`, CUDA SM86; `--embeddings`, `--flash-attn on`, `--pooling last`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-4B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) @ `f4602530db1d980e16da9d7d3a70294cf5c190be` (`Qwen3-Embedding-4B-Q4_K_M.gguf`, `2.33 GiB`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) |
| Target VRAM tier | **Strict 6 GiB** discrete (`4.79 GiB` idle / **`4.87 GiB`** peak (`4,991 MiB`); `5,100 MiB` / `4.98 GiB` declared GPU reservation fits under Keystone's `5,120 MiB` / `5.00 GiB` default managed limit) |
| Context & concurrency | `2×8,192` context (`q8_0` KV), `n_gpu_layers: all` |
| Residency | `restart_only` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4142`); **`0.9857`** mean cosine vs. BF16 (`min 0.9806`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--flash-attn --approve-option=--pooling
keystone deploy model --file llamacpp/qwen3-embedding-4b-q4km-6gib/deployment.yaml
keystone start deployment qwen3-emb-4b-q4km-6gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `22.26` | **44.9** | 1,213 |
| `~32 tok` (`27` actual) | `16` | `262.84` | **60.9** | 1,666 |
| `~32 tok` (`29` actual) | `64` | `994.65` | **64.3** | 1,856 |
| `~512 tok` (`500` actual) | `1` | `75.56` | **13.2** | 6,618 |
| `~512 tok` (`500` actual) | `16` | `1,152.45` | **13.9** | 6,947 |
| `~512 tok` (`501` actual) | `64` | `4,472.46` | **14.3** | 7,167 |
| `~4,096 tok` (`3,956` actual) | `1` | `644.60` | **1.6** | 6,137 |
| `~4,096 tok` (`3,956` actual) | `4` | `2,445.64` | **1.6** | 6,470 |
| `~8,192 tok` (`7,925` actual) | `1` | `1,602.34` | **0.6** | 4,946 |
| `~8,192 tok` (`7,925` actual) | `4` | `6,174.06` | **0.6** | 5,134 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `12.8` | 6,439 | `75.3` | `76.7` | `0` |
| `1` | `C4` | `15.2` | 7,632 | `255.5` | `265.5` | `0` |
| `1` | `C8` | `15.3` | 7,700 | `510.6` | `517.2` | `0` |
| `1` | `C16` | `15.4` | **7,722** | `1,032.2` | `1,040.2` | `0` |
| `16` | `C1` | `13.5` | 6,788 | `1,154.7` | `1,176.5` | `0` |
| `16` | `C4` | `15.2` | 7,681 | `4,103.6` | `4,281.0` | `0` |
| `16` | `C8` | `15.3` | 7,695 | `8,269.2` | `8,377.5` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`2560`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | Native `2560` PASS; truncated dims cleanly rejected (`400 invalid_request`) | `400 api_mismatch` | `400 invalid_request` |
