# BGE-M3 FP16 on llama.cpp (4 GiB tier, `api: embeddings`)

**Strict 4 GiB discrete GPU recipe** (`1.20 GiB` idle / **`1.25 GiB`** peak VRAM, `2.93 GiB` declared GPU reservation `<= 3.00 GiB` default managed limit) serving full `8,192` context with `--pooling cls` at **`30,338 tok/s`** uncached (`C4`) and **`0.999987`** mean cosine vs. vLLM.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-bge-m3-fp16-4gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/bge-m3-fp16-4gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/bge-m3-fp16-4gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-bge-m3-fp16-4gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | `llama.cpp 1.2.0-dev` (`a08d6ab`, CUDA SM86; `--embeddings`, `--flash-attn on`, `--pooling cls`) |
| Checkpoint | [`gpustack/bge-m3-GGUF`](https://huggingface.co/gpustack/bge-m3-GGUF) @ `2d48f1737679ad900d5c26c5aad5410e9c70fdca` (`bge-m3-FP16.gguf`, `1.08 GiB`, MIT) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 4 GiB** discrete (`1.20 GiB` idle / **`1.25 GiB`** peak; `2.93 GiB` Keystone startup / declared reservation `<= 3.00 GiB` default managed limit) |
| Context & concurrency | `2×8,192` context, `n_gpu_layers: all`, `--pooling cls` |
| Residency & parking | `restart_only` |
| Startup | `36 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.2270`, plain queries); **`0.999987`** mean cosine vs. vLLM (`min 0.999979`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/llama-server --name llamacpp --approve-option=--flash-attn --approve-option=--pooling
keystone deploy model --file llamacpp/bge-m3-fp16-4gib/deployment.yaml
keystone start deployment bge-m3-llamacpp-fp16-4gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-ref.json](bench/parity-vs-ref.json).

> **Tokenizer note:** XLM-RoBERTa's SentencePiece tokenizer encodes the benchmark passage at ~`1.49×` more tokens than Qwen BPE, so the `~512` and `~4,096` sweep targets measure `747` and `5,899` actual tokens per input. The `7,600` target tokenized to `10,958` tokens (`> 8,192` context) and was cleanly rejected with HTTP `400 engine_rejected` (preserved in `bench/results.json`).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`36` actual) | `1` | `18.35` | **54.5** | 1,962 |
| `~32 tok` (`36` actual) | `16` | `89.37` | **179.0** | 6,445 |
| `~32 tok` (`36` actual) | `64` | `364.19` | **175.7** | 6,299 |
| `~512 tok` (`747` actual) | `1` | `32.82` | **30.5** | 22,763 |
| `~512 tok` (`747` actual) | `16` | `442.59` | **36.2** | 27,005 |
| `~512 tok` (`747` actual) | `64` | `1,733.18` | **36.9** | 27,590 |
| `~4,096 tok` (`5,899` actual) | `1` | `459.51` | **2.2** | 12,838 |
| `~4,096 tok` (`5,899` actual) | `4` | `1,793.50` | **2.2** | 13,156 |

### Uncached Concurrency (`~747` actual tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `31.8` | 23,980 | `29.8` | `34.5` | `0` |
| `1` | `C4` | `43.8` | 33,076 | `85.5` | `97.2` | `0` |
| `1` | `C8` | `44.9` | 33,956 | `171.8` | `175.2` | `0` |
| `1` | `C16` | `45.2` | **34,178** | `345.0` | `348.5` | `0` |
| `16` | `C1` | `34.9` | 26,405 | `441.1` | `453.6` | `0` |
| `16` | `C4` | `40.1` | 30,338 | `1,556.7` | `1,601.6` | `0` |
| `16` | `C8` | `40.4` | 30,605 | `3,119.2` | `3,131.3` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` (non-MRL) | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | Native `1024` PASS; truncated dims cleanly rejected (`400 invalid_request`) | `400 api_mismatch` | `400 invalid_request` |
