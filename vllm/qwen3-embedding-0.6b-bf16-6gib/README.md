# Qwen3-Embedding-0.6B BF16 on stock vLLM 0.35.0 (6 GiB tier, 16k ctx, `api: embeddings`)

**Official unquantized BF16 recipe** for **6 GiB+** discrete GPUs (`3.51 GiB` idle / **`3.61 GiB`** peak VRAM, `4.96 GiB` Keystone startup `<= 5.00 GiB` default managed limit). Serves `16,384` context, `32` concurrent streams, Matryoshka `dimensions` (`32`–`1024`), and verified **`deep` parking** (`440 MiB` parked, **`3 s`** auto-wake) at **`42,795 tok/s`** uncached (`512t×16 C4`) and **`315.5 inp/s`** (`32t×64`).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-qwen3-embedding-0.6b-bf16-6gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/qwen3-embedding-0.6b-bf16-6gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/qwen3-embedding-0.6b-bf16-6gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-qwen3-embedding-0.6b-bf16-6gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling` rendered by Keystone, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (`1.11 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 6 GiB** discrete (`3.51 GiB` idle / **`3.61 GiB`** peak; `4.96 GiB` Keystone startup / declared reservation `<= 5.00 GiB` default managed limit) |
| Context & concurrency | `16,384` context, `max_concurrent_requests: 32`, `1,950 MiB` BF16 KV |
| Residency & parking | `deep`: parks down to **`440 MiB`**, auto-wakes on `POST /v1/embeddings` in **`3 s`** (HTTP `200`) |
| Startup | `115 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.3753`); **`0.99989`** mean cosine vs. 32k BF16 (`min 0.99986`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/vllm-venv --name vllm --approve-option=--hf-overrides
keystone deploy model --file vllm/qwen3-embedding-0.6b-bf16-6gib/deployment.yaml
keystone start deployment qwen3-emb-06b-vllm-bf16-6gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `27.51` | **36.4** | 982 |
| `~32 tok` (`27` actual) | `16` | `85.55` | **187.0** | 5,120 |
| `~32 tok` (`29` actual) | `64` | `202.88` | **315.5** | 9,099 |
| `~512 tok` (`500` actual) | `1` | `43.84` | **22.8** | 11,406 |
| `~512 tok` (`500` actual) | `16` | `283.81` | **56.4** | 28,209 |
| `~512 tok` (`501` actual) | `64` | `951.38` | **67.3** | 33,692 |
| `~4,096 tok` (`3,956` actual) | `1` | `156.69` | **6.4** | 25,247 |
| `~4,096 tok` (`3,956` actual) | `4` | `572.34` | **7.0** | 27,648 |
| `~8,192 tok` (`7,925` actual) | `1` | `375.69` | **2.7** | 21,095 |
| `~8,192 tok` (`7,925` actual) | `4` | `1,355.94` | **2.9** | 23,379 |
| `~16,000 tok` (`15,431` actual) | `1` | `917.92` | **1.1** | 16,811 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `23.8` | 11,953 | `39.6` | `57.1` | `0` |
| `1` | `C4` | `59.1` | 29,678 | `50.7` | `79.7` | `0` |
| `1` | `C8` | `78.9` | 39,622 | `86.1` | `130.0` | `0` |
| `1` | `C16` | `82.5` | 41,486 | `176.6` | `197.7` | `0` |
| `16` | `C1` | `55.5` | 27,994 | `280.7` | `309.4` | `0` |
| `16` | `C4` | `84.8` | 42,795 | `690.5` | `873.2` | `0` |
| `16` | `C8` | `87.2` | **43,959** | `1,384.9` | `1,434.4` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `512`, `1024` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`440 MiB` parked, `3 s` wake) | `400 api_mismatch` | `400 invalid_request` |
