# Qwen3-Embedding-8B W4A16 (AWQ-INT4) on stock vLLM 0.35.0 (12 GiB tier + 8 GiB companion, `api: embeddings`)

**Smallest vLLM recipe for Qwen3-Embedding-8B** (`7.48 GiB` idle / `7.75 GiB` peak VRAM at `16k` context, `10.63 GiB` Keystone startup; companion [deployment-8gib.yaml](deployment-8gib.yaml) runs at **`5.77 GiB` idle / `5.82 GiB` peak** at `4k` context). Supports Matryoshka `dimensions` truncation (`32`–`4096`), `deep` parking (`432 MiB` parked, `10 s` auto-wake), `119.7 inputs/s` short-text batching (`32t × 64`), and `4,401 tok/s` uncached batched throughput (`512t × 16 C4`).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-qwen3-embedding-8b-awq-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/qwen3-embedding-8b-awq-12gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/qwen3-embedding-8b-awq-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-qwen3-embedding-8b-awq-12gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling` rendered by Keystone, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`drawais/Qwen3-Embedding-8B-AWQ-INT4`](https://huggingface.co/drawais/Qwen3-Embedding-8B-AWQ-INT4) @ `8837b8b9a0ba2f087212e8750ff45ee5ffe5a6ef` (`5.65 GiB`, `compressed-tensors` symmetric W4A16 group-128 Marlin) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `615.71.09`, CUDA `13.4`) |
| Target VRAM tier | **12 GiB** discrete (`deployment.yaml`: `7.48 GiB` idle / **`7.75 GiB`** peak, `10.63 GiB` Keystone startup); **8 GiB** companion ([deployment-8gib.yaml](deployment-8gib.yaml): `5.77 GiB` idle / **`5.82 GiB`** peak, `6.03 GiB` measured startup peak) |
| Context & concurrency | `16,384` context, `max_concurrent_requests: 16`, `2,600 MiB` BF16 KV (`deployment.yaml`); `4,096` context, `C8`, `cuda_graphs: false` (`deployment-8gib.yaml`) |
| Residency & parking | `deep` (`deployment.yaml`): parks down to **`432 MiB`**, auto-wakes in **`10 s`** with wake canary PASS; `deployment-8gib.yaml` uses `restart_only` to declare a portable `6,800 MiB` GPU reservation (also tested with `deep`: `368 MiB` parked, `10 s` wake PASS) |
| Startup | `72 s` (`16k`, CUDA graphs on) · `68 s` (`4k` eager) |
| Quality & parity | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.4502`); cosine parity vs. vLLM BF16: `0.9729` mean (`0.9641` min, `0.9791` max) |
| Measured | `2026-12-23` |

## Quickstart

```bash
# 1. Register vLLM 0.35.0
keystone engine add /path/to/vllm-venv --name vllm \
  --approve-option=--hf-overrides

# 2. Deploy and start (12 GiB tier, 16k ctx, deep park)
keystone deploy model --file vllm/qwen3-embedding-8b-awq-12gib/deployment.yaml
keystone start deployment qwen3-emb-8b-vllm-awq-12gib --wait

# Or for an 8 GiB card (4k ctx, eager mode, 5.82 GiB peak VRAM):
# keystone deploy model --file vllm/qwen3-embedding-8b-awq-12gib/deployment-8gib.yaml
# keystone start deployment qwen3-emb-8b-vllm-awq-8gib --wait

# 3. Verify embeddings + Matryoshka truncation through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen3-emb-8b-vllm-awq-12gib","input":["a quiet library","tall shelves of old books"],"dimensions":1024}'
```

## Measured Performance (`12 GiB` tier, `16k` ctx)

Measured through Keystone `0.6.0` on `1× NVIDIA GeForce RTX 3090 24 GB` (`2026-12-23`). Full data: [bench/results.json](bench/results.json) · [bench/results-8gib.json](bench/results-8gib.json) · [bench/park.json](bench/park.json) · [bench/park-8gib.json](bench/park-8gib.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`24` actual) | `1` | `25.55` | **39.1** | 939 |
| `~32 tok` (`24` actual) | `16` | `152.38` | **105.0** | 2,520 |
| `~32 tok` (`24` actual) | `64` | `534.58` | **119.7** | 2,873 |
| `~512 tok` (`496` actual) | `1` | `135.80` | **7.4** | 3,653 |
| `~512 tok` (`496` actual) | `16` | `1,894.56` | **8.4** | 4,189 |
| `~512 tok` (`496` actual) | `64` | `7,903.66` | **8.1** | 4,016 |
| `~4,096 tok` (`3,952` actual) | `1` | `1,057.53` | **0.9** | 3,737 |
| `~4,096 tok` (`3,952` actual) | `4` | `4,212.03` | **0.9** | 3,753 |
| `~8,192 tok` (`7,921` actual) | `1` | `1,187.53` | **0.8** | 6,670 |
| `~8,192 tok` (`7,921` actual) | `4` | `9,143.40` | **0.4** | 3,465 |
| `~16,000 tok` (`15,427` actual) | `1` | `2,631.09` | **0.4** | 5,863 |

### Concurrency (`~512` tokens/input)

> **Prefix-caching note:** In the `batch_size = 1` sweep below, `C4` replayed the 12 prompts already cached in vLLM's automatic prefix cache from `C1` (100% cache hit → `17,634 tok/s`), and `C8`/`C16` saw ~50% repeat hits. Use the **`batch_size = 16`** rows (`4,084–4,401 tok/s`) and `C1` (`3,749 tok/s`) for **uncached** throughput comparisons.

| Batch size | Clients | Cache regime | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `C1` | Uncached | `7.6` | 3,749 | `137.4` | `140.2` | `0` |
| `1` | `C4` | Repeat prefix-cache hits | `35.6` | 17,634 | `109.5` | `117.3` | `0` |
| `1` | `C8` | Mixed (~50% cached) | `14.0` | 6,953 | `542.7` | `797.6` | `0` |
| `1` | `C16` | Mixed (~50% cached) | `14.6` | 7,256 | `738.8` | `1,974.8` | `0` |
| `16` | `C1` | Uncached | `8.4` | 4,143 | `2,022.3` | `2,025.5` | `0` |
| `16` | `C4` | Uncached | **8.9** | **4,401** | `7,453.3` | `7,981.1` | `0` |
| `16` | `C8` | Uncached | `8.2` | 4,084 | `15,454.3` | `15,498.2` | `0` |

### Companion `8 GiB` Profile (`deployment-8gib.yaml`, `4k` ctx, `cuda_graphs: false`)

- **VRAM:** `5.77 GiB` idle / **`5.82 GiB`** peak (`6.03 GiB` Keystone measured startup peak; `resources: {gpu: 6800MiB, ram: 14GiB}` passes 8 GiB standalone admission under the default `7,168 MiB` managed limit).
- **Throughput:** `95.8 inputs/s` (`2,299 tok/s`) @ `32t × 16`; `8.0 inputs/s` (`3,979 tok/s`) @ `512t × 16`; `3,724 tok/s` @ `4k × 4`; `4,379 tok/s` @ `C8` (`512t × 1`, `0` errors).
- **Contract & Quality:** `8/8` retrieval (`0.4498` margin), `0.9728` mean cosine vs. BF16, MRL `256`/`1024`/`4096` PASS.

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`4096`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `1024`, `4096` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`432 MiB` parked, `10 s` wake) | `400 api_mismatch` | `400 invalid_request` |

## Precision Tradeoff Note

`drawais/Qwen3-Embedding-8B-AWQ-INT4` is a symmetric group-128 W4A16 checkpoint (`compressed-tensors`). Across the 24-vector retrieval corpus, its embeddings average **`0.9729` cosine similarity** against unquantized BF16 (versus **`0.9903`** for llama.cpp `Q4_K_M` and **`0.9996`** for llama.cpp `Q8_0`), while keeping `8/8` retrieval accuracy and delivering **`2.9×` higher short-text batch throughput** (`119.7` vs. `41.5 inputs/s` at `32t × 64`), `+16%` higher uncached `512t × 16` throughput (`4,401` vs. `3,796 tok/s`), Matryoshka truncation, and `deep` parking. If you need near-exact BF16 vector parity on a 12 GiB GPU, use [llamacpp/qwen3-embedding-8b-q8_0-12gib](../../llamacpp/qwen3-embedding-8b-q8_0-12gib/); on 24 GiB+, use [vllm/qwen3-embedding-8b-bf16-24gib](../qwen3-embedding-8b-bf16-24gib/). See the full [VRAM-tier comparison](../../comparisons/qwen3-embedding-8b-vram-tiers/).
