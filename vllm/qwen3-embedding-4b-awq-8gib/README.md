# Qwen3-Embedding-4B AWQ-INT4 on stock vLLM 0.35.0 (6–8 GiB tier, `api: embeddings`)

**Smallest physical VRAM footprint and highest short-text batching** across all tested `Qwen3-Embedding-4B` recipes:
- **Primary (`16k` ctx, [deployment.yaml](deployment.yaml)):** `5.36 GiB` idle / **`5.61 GiB`** physical peak VRAM, **`173.0 inp/s`** (`32t×64`), **`8,422 tok/s`** uncached (`512t×16 C4`), Matryoshka `dimensions` PASS, **`deep` park `477 MiB` → `6 s` auto-wake**.
- **Companion (`8k` ctx, [deployment-6gib.yaml](deployment-6gib.yaml)):** `4.19 GiB` idle / **`4.44 GiB`** physical peak VRAM (`6.33 GiB` Keystone startup reservation — strict `8 GiB` fit under default reserve, or `6 GiB` physically), **`166.8 inp/s`**, **`8,409 tok/s`**, **`deep` park `477 MiB` → `5 s` auto-wake**.

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (`api: embeddings`) |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, CUDA `13.0`; `--runner pooling`, `--hf-overrides '{"is_matryoshka": true}'`) |
| Checkpoint | [`drawais/Qwen3-Embedding-4B-AWQ-INT4`](https://huggingface.co/drawais/Qwen3-Embedding-4B-AWQ-INT4) @ `4bc9db2f5d926943543f006c4db400755c967553` (`2.47 GiB` W4A16 `compressed-tensors`, Apache-2.0) |
| Hardware measured | 1× NVIDIA GeForce RTX 3090 `24 GB` (SM86, Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) |
| Target VRAM tier | **6–8 GiB** discrete (`4.44 GiB` peak at `8k`; `5.61 GiB` peak at `16k`; Keystone startup estimates `6.33 GiB` / `8.28 GiB`) |
| Residency & parking | `deep`: parks down to **`477 MiB`**, auto-wakes in **`5–6 s`** (HTTP `200`) |
| Quality | Retrieval Top-1 **`8/8`** (`MRR 1.0`, mean margin `0.3884`); `0.9605` mean cosine vs. BF16 (`min 0.9497`) |
| Measured | `2026-12-26` |

> **Cosine parity tradeoff:** W4A16 AWQ-INT4 scores `8/8` (`MRR 1.0`) on retrieval and delivers `2.9–3.0×` faster short-text batching than `llama.cpp`, plus Matryoshka truncation and `5–6 s` deep parking, at `0.9605` mean cosine vs. BF16. If your index requires near-lossless BF16 vector parity on an 8 GiB card, use [llamacpp/qwen3-embedding-4b-q8_0-8gib](../../llamacpp/qwen3-embedding-4b-q8_0-8gib/) (`0.9995` cosine) or [vllm/qwen3-embedding-4b-bf16-12gib](../qwen3-embedding-4b-bf16-12gib/) on 12 GiB (`0.99993` cosine).

## Quickstart

```bash
keystone engine add /path/to/vllm-venv --name vllm --approve-option=--hf-overrides

# 16k ctx (5.61 GiB physical peak)
keystone deploy model --file vllm/qwen3-embedding-4b-awq-8gib/deployment.yaml
keystone start deployment qwen3-emb-4b-vllm-awq-8gib --wait

# Or 8k ctx (4.44 GiB physical peak, 6.33 GiB Keystone startup — strict 8 GiB fit)
keystone deploy model --file vllm/qwen3-embedding-4b-awq-8gib/deployment-6gib.yaml
keystone start deployment qwen3-emb-4b-vllm-awq-6gib --wait
```

## Measured Performance (`16k` primary)

Full data: [bench/results.json](bench/results.json) · [bench/park.json](bench/park.json) · [bench/results-6gib.json](bench/results-6gib.json) · [bench/park-6gib.json](bench/park-6gib.json) · [bench/parity-vs-bf16.json](bench/parity-vs-bf16.json).

### Batch Size × Input Length (`16k`)

| Input length | Batch size | Median latency (ms) | Throughput (inputs/s) | Throughput (tokens/s) |
|---:|---:|---:|---:|---:|
| `~32 tok` (`27` actual) | `1` | `31.41` | **31.8** | 860 |
| `~32 tok` (`27` actual) | `16` | `112.00` | **142.9** | 3,911 |
| `~32 tok` (`29` actual) | `64` | `370.02` | **173.0** | 4,989 |
| `~512 tok` (`500` actual) | `1` | `79.53` | **12.6** | 6,287 |
| `~512 tok` (`500` actual) | `16` | `1,028.07` | **15.6** | 7,787 |
| `~512 tok` (`501` actual) | `64` | `3,981.00` | **16.1** | 8,052 |
| `~4,096 tok` (`3,956` actual) | `1` | `566.65` | **1.8** | 6,981 |
| `~4,096 tok` (`3,956` actual) | `4` | `2,190.60` | **1.8** | 7,224 |
| `~8,192 tok` (`7,925` actual) | `1` | `1,245.93` | **0.8** | 6,361 |
| `~8,192 tok` (`7,925` actual) | `4` | `4,978.03` | **0.8** | 6,368 |
| `~16,000 tok` (`15,431` actual) | `1` | `3,018.82` | **0.3** | 5,112 |

### Uncached Concurrency (`~512` tokens/input, `16k`)

| Batch size | Clients | Aggregate (inputs/s) | Aggregate (tokens/s) | Latency p50 (ms) | Latency p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `C1` | `12.3` | 6,146 | `79.5` | `83.9` | `0` |
| `1` | `C4` | `15.7` | 7,874 | `246.4` | `268.7` | `0` |
| `1` | `C8` | `16.4` | 8,238 | `474.8` | `561.9` | `0` |
| `1` | `C16` | `16.8` | 8,431 | `957.4` | `1,040.4` | `0` |
| `16` | `C1` | `15.0` | 7,542 | `1,052.0` | `1,066.3` | `0` |
| `16` | `C4` | `16.7` | 8,422 | `3,813.6` | `4,018.4` | `0` |
| `16` | `C8` | `16.8` | **8,468** | `7,441.9` | `7,687.4` | `0` |

### Companion `8k` (`deployment-6gib.yaml`) Summary

| Metric | Value |
|---|---|
| Peak VRAM (idle / peak) | **`4.19 / 4.44 GiB`** (`6.33 GiB` Keystone startup) |
| Deep park / wake | **`477 MiB`** parked · **`5 s`** auto-wake (HTTP `200`) |
| Short batch (`32t × 64`) | **`166.8 inp/s`** (`4,811 tok/s`) |
| Uncached `512t × 16` (`C4`) | **`8,409 tok/s`** |
| Retrieval & BF16 parity | `8/8` (`MRR 1.0`, margin `0.3884`) · `0.9605` cosine |

## Embeddings Contract

| Single float | `base64` parity | Batch-16 order | Token-ID input | Matryoshka `dimensions` | `deep` park & wake | `/v1/chat/completions` | Unknown field (`stream`) |
|---|---|---|---|---|---|---|---|
| PASS (`2560`-d, norm `1.0`) | PASS (`cos 1.0`) | PASS | PASS | `256`, `1024`, `2560` PASS (`prefix_cosine 1.0`, `norm 1.0`) | PASS (`477 MiB` parked, `5–6 s` wake) | `400 api_mismatch` | `400 invalid_request` |
