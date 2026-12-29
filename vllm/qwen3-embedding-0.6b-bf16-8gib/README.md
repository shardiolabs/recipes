# Qwen3-Embedding-0.6B BF16 on stock vLLM 0.35.0 (8 GiB tier, full 32k ctx, `api: embeddings`)

**Official unquantized BF16 reference recipe** for **8 GiB+** discrete GPUs (`5.31 GiB` idle / **`5.41 GiB`** peak VRAM, `6.91 GiB` Keystone startup `<= 7.00 GiB` default managed limit). Serves `32,768` context, `32` concurrent streams, Matryoshka `dimensions` (`32`–`1024`), and verified **`deep` parking** (`440 MiB` parked, **`3 s`** auto-wake) at **`44,767 tok/s`** uncached (`512t×16 C4`) and **`374.5 inp/s`** (`32t×64`).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-qwen3-embedding-0.6b-bf16-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/qwen3-embedding-0.6b-bf16-8gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/qwen3-embedding-0.6b-bf16-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-qwen3-embedding-0.6b-bf16-8gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling` rendered by Keystone, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (`1.11 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 8 GiB** discrete (`5.31 GiB` idle / **`5.41 GiB`** peak; `6.91 GiB` Keystone startup / declared reservation `<= 7.00 GiB` default managed limit) |
| Context & concurrency | `32,768` context, `max_concurrent_requests: 32`, `3,800 MiB` BF16 KV |
| Residency & parking | `deep`: parks down to **`440 MiB`**, auto-wakes on `POST /v1/embeddings` in **`3 s`** (HTTP `200`) |
| Startup | `185 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.3757`); gold BF16 reference (`1.0000` cosine) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/vllm-venv --name vllm --approve-option=--hf-overrides
keystone deploy model --file vllm/qwen3-embedding-0.6b-bf16-8gib/deployment.yaml
keystone start deployment qwen3-emb-06b-vllm-bf16-8gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `25.66` | **39.0** | 1,052 |
| `~32 tok` (`27` actual) | `16` | `76.19` | **210.0** | 5,749 |
| `~32 tok` (`29` actual) | `64` | `170.91` | **374.5** | 10,801 |
| `~512 tok` (`500` actual) | `1` | `41.22` | **24.3** | 12,129 |
| `~512 tok` (`500` actual) | `16` | `261.21` | **61.3** | 30,650 |
| `~512 tok` (`501` actual) | `64` | `924.17` | **69.3** | 34,684 |
| `~4,096 tok` (`3,956` actual) | `1` | `154.83` | **6.5** | 25,551 |
| `~4,096 tok` (`3,956` actual) | `4` | `557.59` | **7.2** | 28,379 |
| `~8,192 tok` (`7,925` actual) | `1` | `377.32` | **2.7** | 21,003 |
| `~8,192 tok` (`7,925` actual) | `4` | `1,372.30` | **2.9** | 23,100 |
| `~16,000 tok` (`15,431` actual) | `1` | `927.56` | **1.1** | 16,636 |
| `~31,000 tok` (`29,903` actual) | `1` | `2,711.29` | **0.4** | 11,029 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `25.6` | 12,821 | `38.1` | `42.0` | `0` |
| `1` | `C4` | `55.6` | 27,913 | `62.2` | `79.1` | `0` |
| `1` | `C8` | `77.2` | 38,745 | `87.5` | `139.7` | `0` |
| `1` | `C16` | `77.9` | 39,194 | `172.8` | `244.8` | `0` |
| `16` | `C1` | `56.9` | 28,683 | `274.0` | `295.5` | `0` |
| `16` | `C4` | `88.8` | **44,767** | `649.1` | `804.8` | `0` |
| `16` | `C8` | `88.6` | 44,696 | `1,381.2` | `1,423.0` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `512`, `1024` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`440 MiB` parked, `3 s` wake) | `400 api_mismatch` | `400 invalid_request` |
