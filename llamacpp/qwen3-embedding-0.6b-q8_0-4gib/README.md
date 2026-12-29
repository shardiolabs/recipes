# Qwen3-Embedding-0.6B Q8_0 on llama.cpp (4 GiB tier, `api: embeddings`)

**Strict 4 GiB discrete GPU recipe** (`2.23 GiB` idle / **`2.25 GiB`** peak VRAM, `2.34 GiB` declared GPU reservation `<= 3.00 GiB` default managed limit) running `2×8,192` `q8_0` KV slots at **`23,098 tok/s`** uncached (`512t×16 C4`) with **`0.99906`** mean cosine vs. vLLM BF16 and `8/8` (`MRR 1.0`) retrieval.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3-embedding-0.6b-q8_0-4gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3-embedding-0.6b-q8_0-4gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3-embedding-0.6b-q8_0-4gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3-embedding-0.6b-q8_0-4gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (`a08d6ab`, CUDA SM86; `--embeddings`, `--flash-attn on`, `--pooling last`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) @ `370f27d7550e0def9b39c1f16d3fbaa13aa67728` (`Qwen3-Embedding-0.6B-Q8_0.gguf`, `0.60 GiB`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 4 GiB** discrete (`2.23 GiB` idle / **`2.25 GiB`** peak; `2.34 GiB` Keystone startup / declared reservation `<= 3.00 GiB` default managed limit) |
| Context & concurrency | `2×8,192` context (`q8_0` KV), `n_gpu_layers: all` |
| Residency & parking | `restart_only` |
| Startup | `23 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.3777`); **`0.99906`** mean cosine vs. BF16 (`min 0.99833`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/llama-server --name llamacpp --approve-option=--flash-attn --approve-option=--pooling
keystone deploy model --file llamacpp/qwen3-embedding-0.6b-q8_0-4gib/deployment.yaml
keystone start deployment qwen3-emb-06b-q8-4gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `14.73` | **67.9** | 1,833 |
| `~32 tok` (`27` actual) | `16` | `159.51` | **100.3** | 2,746 |
| `~32 tok` (`29` actual) | `64` | `643.16` | **99.5** | 2,870 |
| `~512 tok` (`500` actual) | `1` | `29.94` | **33.4** | 16,703 |
| `~512 tok` (`500` actual) | `16` | `414.41` | **38.6** | 19,319 |
| `~512 tok` (`501` actual) | `64` | `1,557.29` | **41.1** | 20,583 |
| `~4,096 tok` (`3,956` actual) | `1` | `253.78` | **3.9** | 15,588 |
| `~4,096 tok` (`3,956` actual) | `4` | `949.39` | **4.2** | 16,668 |
| `~7,600 tok` (`7,331` actual) | `1` | `603.79` | **1.7** | 12,142 |
| `~7,600 tok` (`7,331` actual) | `4` | `2,263.19` | **1.8** | 12,957 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `31.3` | 15,673 | `30.2` | `35.4` | `0` |
| `1` | `C4` | `44.3` | 22,248 | `82.8` | `99.2` | `0` |
| `1` | `C8` | `46.1` | 23,154 | `166.8` | `171.3` | `0` |
| `1` | `C16` | `46.2` | 23,252 | `333.7` | `337.0` | `0` |
| `16` | `C1` | `37.1` | 18,711 | `416.6` | `427.9` | `0` |
| `16` | `C4` | `45.8` | 23,098 | `1,350.3` | `1,444.3` | `0` |
| `16` | `C8` | `46.6` | **23,479** | `2,701.9` | `2,718.1` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | Native `1024` PASS; truncated dims cleanly rejected (`400 invalid_request`) | `400 api_mismatch` | `400 invalid_request` |
