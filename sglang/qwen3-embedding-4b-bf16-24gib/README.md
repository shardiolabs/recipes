# Qwen3-Embedding-4B BF16 on stock SGLang 1.0.1 (24 GiB tier, full 32k ctx, `api: embeddings`)

**Official unquantized BF16** on stock **SGLang `1.0.1`** for **24 GiB+** discrete GPUs (`14.27 GiB` idle / **`14.95 GiB`** sampled peak VRAM, `14.92 GiB` Keystone startup reservation). Leads single-request long-context prefill (`6,642 tok/s` at `8k×4`, `4,053 tok/s` at `31k×1`) and `512t×16` single-client (`7,945 tok/s`) with `0.99986` mean cosine parity vs. vLLM BF16.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-qwen3-embedding-4b-bf16-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/qwen3-embedding-4b-bf16-24gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/qwen3-embedding-4b-bf16-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-qwen3-embedding-4b-bf16-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, CUDA `13.2`; `--is-embedding` rendered by Keystone, `--json-model-override-args '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) @ `5cf2132abc99cad020ac570b19d031efec650f2b` (`7.49 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) |
| Target VRAM tier | **24 GiB+** discrete (`14.27 GiB` idle / **`14.95 GiB`** (`15,311 MiB`) sampled peak; exceeds a 16 GiB card's `~14.71 GiB` default 8%-reserve managed limit and `memory.request: 14000MiB`, while fitting 24 GiB's `~22.08 GiB` limit with `>7 GiB` headroom) |
| Context & concurrency | Full `32,768` context, `max_concurrent_requests: 32`, `4,700 MiB` BF16 KV, `chunked_prefill_size: 8192` |
| Residency & parking | `restart_only` (deep-park wake failed during live testing on `SGLang 1.0.1` `--is-embedding`; see [sglang/qwen3-embedding-8b-bf16-24gib](../qwen3-embedding-8b-bf16-24gib/); use [vLLM BF16](../../vllm/qwen3-embedding-4b-bf16-24gib/) when `deep` parking is needed) |
| Startup | `137 s` |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4237`); **`0.99986`** mean cosine vs. vLLM BF16 (`min 0.99980`) |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/sglang-venv --name sglang \
  --approve-option=--json-model-override-args
keystone deploy model --file sglang/qwen3-embedding-4b-bf16-24gib/deployment.yaml
keystone start deployment qwen3-emb-4b-sglang-bf16-24gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`), unique prefixes per concurrency request (uncached). Full data: [bench/results.json](bench/results.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `45.09` | **22.2** | 599 |
| `~32 tok` (`27` actual) | `16` | `138.83` | **115.3** | 3,155 |
| `~32 tok` (`29` actual) | `64` | `447.82` | **142.9** | 4,122 |
| `~512 tok` (`500` actual) | `1` | `84.29` | **11.9** | 5,932 |
| `~512 tok` (`500` actual) | `16` | `1,007.70` | **15.9** | 7,945 |
| `~512 tok` (`501` actual) | `64` | `3,829.31` | **16.7** | 8,371 |
| `~4,096 tok` (`3,956` actual) | `1` | `571.99` | **1.7** | 6,916 |
| `~4,096 tok` (`3,956` actual) | `4` | `2,152.19` | **1.9** | 7,352 |
| `~8,192 tok` (`7,925` actual) | `1` | `1,251.26` | **0.8** | 6,334 |
| `~8,192 tok` (`7,925` actual) | `4` | `4,772.52` | **0.8** | 6,642 |
| `~16,000 tok` (`15,431` actual) | `1` | `2,913.02` | **0.3** | 5,297 |
| `~31,000 tok` (`29,903` actual) | `1` | `7,377.52` | **0.1** | 4,053 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `11.2` | 5,639 | `87.0` | `89.8` | `0` |
| `1` | `C4` | `14.9` | 7,458 | `255.6` | `288.1` | `0` |
| `1` | `C8` | `15.6` | 7,823 | `496.3` | `561.4` | `0` |
| `1` | `C16` | `16.3` | 8,196 | `971.0` | `1,024.7` | `0` |
| `16` | `C1` | `15.5` | 7,815 | `1,014.1` | `1,018.1` | `0` |
| `16` | `C4` | `17.1` | 8,645 | `3,692.8` | `4,297.5` | `0` |
| `16` | `C8` | `17.2` | **8,668** | `7,400.8` | `7,424.3` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|
| PASS (`2560`-d, norm `0.9970`) | `cos 0.99992` (`base64` vs. separate `float` call; BF16 kernel variance below strict `0.999999` check, `base64_parity.pass: false` in `results.json`) | PASS | PASS | `256`, `1024`, `2560` PASS (`prefix_cosine >= 0.9999`; norms `1.0028` / `0.9991` / `0.9974`) | `400 api_mismatch` | `400 invalid_request` |

## Comparison Note

Compared with [vLLM BF16 24 GiB](../../vllm/qwen3-embedding-4b-bf16-24gib/), SGLang `1.0.1` edges ahead on long-context prefill (`6,642` vs. `6,491 tok/s` at `8k×4`, `4,053` vs. `3,848 tok/s` at `31k×1`), while vLLM uses `2.08 GiB` less VRAM (`12.87` vs. `14.95 GiB`), leads short-text batching (`163.1` vs. `142.9 inp/s` at `32t×64`), produces bit-identical `1.000000` float/`base64` parity, and supports `deep` parking (`497 MiB` parked, `15 s` wake). For **16 GiB** cards in unquantized BF16, use [vLLM BF16 16 GiB](../../vllm/qwen3-embedding-4b-bf16-16gib/) (`16k` ctx, `10.64 GiB` peak, `12.19 GiB` startup).
