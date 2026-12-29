# Qwen3-Embedding-0.6B F16 on llama.cpp (4 GiB tier, `api: embeddings`)

**Strict 4 GiB discrete GPU recipe** (`2.78 GiB` idle / **`2.85 GiB`** peak VRAM, `2.93 GiB` declared GPU reservation `<= 3.00 GiB` default managed limit) running `2×8,192` `q8_0` KV slots at **`26,867 tok/s`** uncached (`512t×16 C4`) with **`0.99975`** mean cosine vs. vLLM BF16 and `8/8` (`MRR 1.0`) retrieval.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3-embedding-0.6b-f16-4gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3-embedding-0.6b-f16-4gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3-embedding-0.6b-f16-4gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3-embedding-0.6b-f16-4gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (`a08d6ab`, CUDA SM86; `--embeddings`, `--flash-attn on`, `--pooling last`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) @ `370f27d7550e0def9b39c1f16d3fbaa13aa67728` (`Qwen3-Embedding-0.6B-f16.gguf`, `1.12 GiB`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 4 GiB** discrete (`2.78 GiB` idle / **`2.85 GiB`** peak; `2.93 GiB` Keystone startup / declared reservation `<= 3.00 GiB` default managed limit) |
| Context & concurrency | `2×8,192` context (`q8_0` KV), `n_gpu_layers: all` |
| Residency & parking | `restart_only` |
| Startup | `39 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.3755`); **`0.99975`** mean cosine vs. BF16 (`min 0.99926`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/llama-server --name llamacpp --approve-option=--flash-attn --approve-option=--pooling
keystone deploy model --file llamacpp/qwen3-embedding-0.6b-f16-4gib/deployment.yaml
keystone start deployment qwen3-emb-06b-f16-4gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `19.14` | **52.2** | 1,410 |
| `~32 tok` (`27` actual) | `16` | `187.99` | **85.1** | 2,330 |
| `~32 tok` (`29` actual) | `64` | `725.93` | **88.2** | 2,543 |
| `~512 tok` (`500` actual) | `1` | `26.48` | **37.8** | 18,882 |
| `~512 tok` (`500` actual) | `16` | `368.33` | **43.4** | 21,736 |
| `~512 tok` (`501` actual) | `64` | `1,394.28` | **45.9** | 22,990 |
| `~4,096 tok` (`3,956` actual) | `1` | `257.92` | **3.9** | 15,338 |
| `~4,096 tok` (`3,956` actual) | `4` | `979.38` | **4.1** | 16,157 |
| `~7,600 tok` (`7,331` actual) | `1` | `600.15` | **1.7** | 12,215 |
| `~7,600 tok` (`7,331` actual) | `4` | `2,239.27` | **1.8** | 13,095 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `34.1` | 17,084 | `27.4` | `33.2` | `0` |
| `1` | `C4` | `52.0` | 26,113 | `71.1` | `81.3` | `0` |
| `1` | `C8` | `53.9` | 27,050 | `143.4` | `144.5` | `0` |
| `1` | `C16` | `54.1` | **27,212** | `289.1` | `290.4` | `0` |
| `16` | `C1` | `41.4` | 20,877 | `372.6` | `380.8` | `0` |
| `16` | `C4` | `53.3` | 26,867 | `1,148.5` | `1,257.6` | `0` |
| `16` | `C8` | `52.6` | 26,508 | `2,401.4` | `2,434.7` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | Native `1024` PASS; truncated dims cleanly rejected (`400 invalid_request`) | `400 api_mismatch` | `400 invalid_request` |
