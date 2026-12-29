# BGE-M3 on stock vLLM 0.35.0 (6 GiB tier, full 8k ctx, `api: embeddings`)

**High-throughput multilingual `BAAI/bge-m3` reference recipe** for **6 GiB+** discrete GPUs (`1.53 GiB` idle / **`1.72 GiB`** peak VRAM, `4.96 GiB` Keystone startup `<= 5.00 GiB` default managed limit). Uses our bit-exact `safetensors` repack ([`shardiolabs/bge-m3-safetensors`](https://huggingface.co/shardiolabs/bge-m3-safetensors), `max_abs_diff == 0.0` vs. `BAAI/bge-m3@5617a9f6`; rebuild script in [convert/convert_bge_m3_safetensors.py](convert/convert_bge_m3_safetensors.py)). Delivers **`69,781 tok/s`** uncached (`C4`; **`72,731 tok/s`** at `C8`), **`351.7 inp/s`** (`36t×64`), and **`deep` parking** (`428 MiB` → `6 s` wake).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-bge-m3-6gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/bge-m3-6gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/bge-m3-6gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-bge-m3-6gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling` rendered by Keystone) |
| Checkpoint | [`shardiolabs/bge-m3-safetensors`](https://huggingface.co/shardiolabs/bge-m3-safetensors) @ `4167b6cf1d3f3a0908635ec02caaf2aa8d6d89a3` (`2.12 GiB` lossless repack of `BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181`, MIT) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 6 GiB** discrete (`1.53 GiB` idle / **`1.72 GiB`** peak; `4.96 GiB` Keystone startup / declared reservation `<= 5.00 GiB` default managed limit) |
| Context & concurrency | Full `8,192` context (`XLMRobertaModel` encoder, no autoregressive KV cache), `max_concurrent_requests: 32` |
| Residency & parking | `deep`: parks down to **`428 MiB`**, auto-wakes on `POST /v1/embeddings` in **`6 s`** (HTTP `200`) |
| Startup | `191 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.2264`, plain queries); gold reference (`1.000000` cosine) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/vllm-venv --name vllm
keystone deploy model --file vllm/bge-m3-6gib/deployment.yaml
keystone start deployment bge-m3-vllm-6gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/parity-vs-ref.json](bench/parity-vs-ref.json).

> **Tokenizer note:** XLM-RoBERTa's SentencePiece tokenizer encodes the benchmark passage at ~`1.49×` more tokens than Qwen BPE, so the `~512` and `~4,096` sweep targets measure `747` and `5,899` actual tokens per input. The `7,600` target exceeded the `8,192`-token context limit (`> 8,192` tokens) and was cleanly rejected with HTTP `400 engine_rejected` (preserved in `bench/results.json`).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`36` actual) | `1` | `21.41` | **46.7** | 1,681 |
| `~32 tok` (`36` actual) | `16` | `89.28` | **179.2** | 6,452 |
| `~32 tok` (`36` actual) | `64` | `181.97` | **351.7** | 12,606 |
| `~512 tok` (`747` actual) | `1` | `38.95` | **25.7** | 19,179 |
| `~512 tok` (`747` actual) | `16` | `261.29` | **61.2** | 45,743 |
| `~512 tok` (`747` actual) | `64` | `872.70` | **73.3** | 54,794 |
| `~4,096 tok` (`5,899` actual) | `1` | `177.43` | **5.6** | 33,247 |
| `~4,096 tok` (`5,899` actual) | `4` | `594.32` | **6.7** | 39,702 |

### Uncached Concurrency (`~747` actual tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `28.5` | 21,542 | `33.5` | `37.3` | `0` |
| `1` | `C4` | `57.8` | 43,652 | `60.0` | `75.2` | `0` |
| `1` | `C8` | `70.3` | 53,145 | `98.6` | `139.3` | `0` |
| `1` | `C16` | `87.9` | 66,450 | `166.5` | `202.4` | `0` |
| `16` | `C1` | `59.5` | 45,007 | `262.2` | `281.4` | `0` |
| `16` | `C4` | `92.3` | 69,781 | `602.8` | `837.6` | `0` |
| `16` | `C8` | `96.1` | **72,731** | `1,304.6` | `1,324.2` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | `dimensions` (non-MRL) | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | Cleanly rejected (`400 engine_rejected`; BGE-M3 is non-MRL `1024`-d) | PASS (`428 MiB` parked, `6 s` wake) | `400 api_mismatch` | `400 invalid_request` |
