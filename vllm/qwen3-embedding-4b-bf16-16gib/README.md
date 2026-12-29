# Qwen3-Embedding-4B BF16 on stock vLLM 0.35.0 (16 GiB tier, 16k ctx, `api: embeddings`)

**Unquantized official BF16** on **16 GiB** discrete GPUs (`10.39 GiB` idle / **`10.64 GiB`** physical peak VRAM, `12.19 GiB` Keystone startup reservation — `2.52 GiB` below a 16 GiB card's `~14.71 GiB` default managed limit). Serves `16,384` context (`2,400 MiB` BF16 KV), `32` concurrent streams, Matryoshka `dimensions` (`32`–`2560`), and verified **`deep` parking** (`497 MiB` parked, `15 s` auto-wake) at **`8,737 tok/s`** uncached throughput.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-qwen3-embedding-4b-bf16-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/qwen3-embedding-4b-bf16-16gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/qwen3-embedding-4b-bf16-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-qwen3-embedding-4b-bf16-16gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling`, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) @ `5cf2132abc99cad020ac570b19d031efec650f2b` (`7.49 GiB` official BF16, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) |
| Target VRAM tier | **16 GiB** discrete (`10.39 GiB` idle / **`10.64 GiB`** physical peak; `12.19 GiB` Keystone startup reservation fits `~14.71 GiB` default managed limit — see [VRAM Tier Note](#vram-tier-note)) |
| Context & concurrency | `16,384` context, `max_concurrent_requests: 32`, `2,400 MiB` BF16 KV |
| Residency & parking | `deep`: parks down to **`497 MiB`**, auto-wakes on `POST /v1/embeddings` in **`15 s`** (HTTP `200`) |
| Startup | `97 s` (warm weights) |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4240`); **`0.99993`** cosine vs. 32k BF16 |
| Measured | `2026-12-26` |

## Quickstart

```bash
keystone engine add /path/to/vllm-venv --name vllm --approve-option=--hf-overrides
keystone deploy model --file vllm/qwen3-embedding-4b-bf16-16gib/deployment.yaml
keystone start deployment qwen3-emb-4b-vllm-bf16-16gib --wait
```

## Measured Performance

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-26`), unique prefixes per concurrency request (uncached). Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `26.64` | **37.5** | 1,014 |
| `~32 tok` (`27` actual) | `16` | `111.86` | **143.0** | 3,916 |
| `~32 tok` (`29` actual) | `64` | `390.61` | **163.8** | 4,726 |
| `~512 tok` (`500` actual) | `1` | `76.86` | **13.0** | 6,506 |
| `~512 tok` (`500` actual) | `16` | `1,018.59` | **15.7** | 7,860 |
| `~512 tok` (`501` actual) | `64` | `3,875.37` | **16.5** | 8,271 |
| `~4,096 tok` (`3,956` actual) | `1` | `554.43` | **1.8** | 7,135 |
| `~4,096 tok` (`3,956` actual) | `4` | `2,181.10` | **1.8** | 7,255 |
| `~8,192 tok` (`7,925` actual) | `1` | `1,250.94` | **0.8** | 6,335 |
| `~8,192 tok` (`7,925` actual) | `4` | `4,886.40` | **0.8** | 6,487 |
| `~16,000 tok` (`15,431` actual) | `1` | `2,994.69` | **0.3** | 5,153 |

### Uncached Concurrency (`~512` tokens/input)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `12.5` | 6,252 | `78.6` | `80.7` | `0` |
| `1` | `C4` | `15.0` | 7,526 | `257.8` | `281.1` | `0` |
| `1` | `C8` | `16.7` | 8,396 | `459.1` | `544.9` | `0` |
| `1` | `C16` | `17.3` | 8,684 | `923.0` | `1,001.5` | `0` |
| `16` | `C1` | `15.2` | 7,688 | `1,033.5` | `1,046.1` | `0` |
| `16` | `C4` | `17.3` | 8,737 | `3,458.5` | `3,916.1` | `0` |
| `16` | `C8` | `17.4` | **8,780** | `7,171.2` | `7,402.5` | `0` |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`2560`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `1024`, `2560` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`497 MiB` parked, `15 s` wake) | `400 api_mismatch` | `400 invalid_request` |

## VRAM Tier Note

Physical peak VRAM is **`10.64 GiB`** (`10.39 GiB` idle), and Keystone's conservative `vllm_eager_device_estimate` adds `+1.25 GiB` above `memory.request: 11200MiB` for a **`12.19 GiB`** startup reservation. Under Keystone's default `max(8%, 1 GiB)` reserve, that exceeds a `12 GiB` card's `11.00 GiB` managed limit (even tightening `memory.request` cannot clear `11.00 GiB` while remaining above the `10.64 GiB` peak), so this recipe belongs in the **16 GiB** tier (`~14.71 GiB` default managed limit, leaving `2.52 GiB` headroom). On `24 GiB+` GPUs, use [vllm/qwen3-embedding-4b-bf16-24gib](../qwen3-embedding-4b-bf16-24gib/) for full `32,768` context.
