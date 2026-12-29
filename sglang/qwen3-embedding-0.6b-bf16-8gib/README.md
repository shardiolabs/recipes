# Qwen3-Embedding-0.6B BF16 on stock SGLang 1.0.1 (8 GiB tier, full 32k ctx, `api: embeddings`)

**Peak uncached throughput BF16 recipe** for **8 GiB+** discrete GPUs (`6.37 GiB` idle / **`6.67 GiB`** peak VRAM, `6.91 GiB` Keystone startup `<= 7.00 GiB` default managed limit). Hits **`46,377 tok/s`** uncached (`512t×16 C4`; **`47,559 tok/s`** at `C8`) and leads long-context prefill (`26,478 tok/s` at `8k×4`, `12,104 tok/s` at `31k×1`) with **`0.99984`** cosine parity vs. vLLM BF16.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-qwen3-embedding-0.6b-bf16-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/qwen3-embedding-0.6b-bf16-8gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/qwen3-embedding-0.6b-bf16-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-qwen3-embedding-0.6b-bf16-8gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, CUDA `13.2`; `--is-embedding` rendered by Keystone, `--json-model-override-args '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (`1.11 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) |
| Target VRAM tier | **Strict 8 GiB** discrete (`6.37 GiB` idle / **`6.67 GiB`** peak; `6.91 GiB` Keystone startup / declared reservation `<= 7.00 GiB` default managed limit) |
| Context & concurrency | Full `32,768` context, `max_concurrent_requests: 32`, `3,800 MiB` BF16 KV, `chunked_prefill_size: 8192` |
| Residency & parking | `restart_only` (deep-park wake failed during live testing on `SGLang 1.0.1` `--is-embedding`; see [sglang/qwen3-embedding-8b-bf16-24gib](../qwen3-embedding-8b-bf16-24gib/); use [vLLM BF16 8 GiB](../../vllm/qwen3-embedding-0.6b-bf16-8gib/) when `deep` parking is needed) |
| Startup | `395 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.3771`); **`0.99984`** mean cosine vs. vLLM BF16 (`min 0.99980`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/sglang-venv --name sglang --approve-option=--json-model-override-args
keystone deploy model --file sglang/qwen3-embedding-0.6b-bf16-8gib/deployment.yaml
keystone start deployment qwen3-emb-06b-sglang-bf16-8gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`). Every concurrency prompt uses a unique per-request prefix so automatic prefix caching does not inflate measured throughput. Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `35.63` | **28.1** | 758 |
| `~32 tok` (`27` actual) | `16` | `87.85` | **182.1** | 4,986 |
| `~32 tok` (`29` actual) | `64` | `230.01` | **278.2** | 8,026 |
| `~512 tok` (`500` actual) | `1` | `39.24` | **25.5** | 12,742 |
| `~512 tok` (`500` actual) | `16` | `233.41` | **68.5** | 34,300 |
| `~512 tok` (`501` actual) | `64` | `746.20` | **85.8** | 42,956 |
| `~4,096 tok` (`3,956` actual) | `1` | `158.94` | **6.3** | 24,890 |
| `~4,096 tok` (`3,956` actual) | `4` | `498.61` | **8.0** | 31,736 |
| `~8,192 tok` (`7,925` actual) | `1` | `352.14` | **2.8** | 22,505 |
| `~8,192 tok` (`7,925` actual) | `4` | `1,197.23` | **3.3** | 26,478 |
| `~16,000 tok` (`15,431` actual) | `1` | `876.25` | **1.1** | 17,610 |
| `~31,000 tok` (`29,903` actual) | `1` | `2,470.45` | **0.4** | 12,104 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `25.6` | 12,810 | `37.8` | `41.3` | `0` |
| `1` | `C4` | `48.4` | 24,315 | `80.2` | `105.4` | `0` |
| `1` | `C8` | `69.1` | 34,696 | `113.8` | `159.5` | `0` |
| `1` | `C16` | `78.4` | 39,428 | `182.2` | `252.5` | `0` |
| `16` | `C1` | `67.4` | 33,994 | `229.4` | `244.8` | `0` |
| `16` | `C4` | `91.9` | 46,377 | `660.0` | `891.5` | `0` |
| `16` | `C8` | `94.3` | **47,559** | `1,325.2` | `1,386.7` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`1024`-d, norm `1.0015`) | `cos 0.99991` (`base64` vs. separate `float` call; BF16 kernel variance below strict `0.999999` check, `base64_parity.pass: false` in `results.json`) | PASS | PASS | `256`, `512`, `1024` PASS (`prefix_cosine >= 0.9999`; norms `0.9988` / `1.0026` / `0.9989`) | `400 api_mismatch` | `400 invalid_request` |
