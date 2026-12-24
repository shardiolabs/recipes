# Qwen3-Embedding-8B Across 8, 12, and 24 GiB GPUs (`api: embeddings`)

Cross-engine and cross-tier comparison of **Qwen/Qwen3-Embedding-8B** (`4096`-d, Matryoshka `32`–`4096`) measured live through **Keystone `0.6.0`** (`POST /v1/embeddings`) on `1× NVIDIA GeForce RTX 3090 24 GB` (Ubuntu 24.04.5 LTS, Driver `615.71.09`, CUDA `13.4`) on `2026-12-23`.

![Qwen3-Embedding-8B Across 8, 12 & 24 GiB GPUs](charts/qwen3-embedding-8b-tiers-light.png)

## Summary Matrix

All throughput figures in the main table are **uncached** (`32t × 64` short-text batch and `512t × 16` batched concurrency). See [Prefix-Cache Note](#prefix-cache-note) below for the repeat-prompt `batch_size = 1` concurrency numbers recorded in the raw JSONs.

| Tier | Recipe | Engine & Weights | VRAM (Idle / Peak) | Context | Short batch (`32t × 64`) | Uncached batched (`512t × 16`) | Cosine vs. BF16 (`8/8` retrieval) | Parking / MRL |
|---|---|---|---:|---|---:|---:|---:|---|
| **8 GiB** | [llamacpp/qwen3-embedding-8b-q4km-8gib](../../llamacpp/qwen3-embedding-8b-q4km-8gib/) | `llama.cpp 1.2.0-dev` (`d5a0235`), `Q4_K_M` (`4.36 GiB`) | `6.50 / 6.61 GiB` | `1×8k` | `44.0 inp/s` (`47.5` @ `bs=16`) | `3,727 tok/s` | **`0.9903`** (`0.4566` margin) | `restart_only` (`5 s` warm) · native `4096`-d |
| **8 GiB** *(companion)* | [vllm/qwen3-embedding-8b-awq-12gib/deployment-8gib.yaml](../../vllm/qwen3-embedding-8b-awq-12gib/deployment-8gib.yaml) | `vLLM 0.35.0`, `AWQ-INT4` (`5.65 GiB`, eager) | **`5.77 / 5.82 GiB`** | `4k` | `93.0 inp/s` (`95.8` @ `bs=16`) | `4,070 tok/s` | `0.9728` (`0.4498` margin) | `restart_only` (`6,800 MiB` decl.) · MRL PASS |
| **12 GiB** | [llamacpp/qwen3-embedding-8b-q8_0-12gib](../../llamacpp/qwen3-embedding-8b-q8_0-12gib/) | `llama.cpp 1.2.0-dev` (`d5a0235`), `Q8_0` (`7.49 GiB`) | `10.24 / 10.34 GiB` | `2×8k` | `41.5 inp/s` | `3,801 tok/s` | **`0.9996`** (`0.4671` margin) | `restart_only` (`13 s`) · native `4096`-d |
| **12 GiB** | [vllm/qwen3-embedding-8b-awq-12gib](../../vllm/qwen3-embedding-8b-awq-12gib/) | `vLLM 0.35.0`, `AWQ-INT4` (`5.65 GiB`) | `7.48 / 7.75 GiB` | `16k` | `119.7 inp/s` | `4,401 tok/s` | `0.9729` (`0.4502` margin) | **`deep` park (`432 MiB`, `10 s` wake)** · MRL PASS |
| **24 GiB** | [vllm/qwen3-embedding-8b-bf16-24gib](../../vllm/qwen3-embedding-8b-bf16-24gib/) | `vLLM 0.35.0`, official `BF16` (`14.10 GiB`) | `19.17 / 19.41 GiB` | `32k` | `113.6 inp/s` | `4,469 tok/s` | `1.0000` ref (`0.4674` margin) | **`deep` park (`476 MiB`, `23 s` wake)** · MRL PASS |
| **24–32 GiB** | [sglang/qwen3-embedding-8b-bf16-24gib](../../sglang/qwen3-embedding-8b-bf16-24gib/) | `SGLang 1.0.1`, official `BF16` (`14.10 GiB`) | `21.74 / 22.41 GiB` | `32k` | **`131.8 inp/s`** | **`4,494 tok/s`** | **`0.9999`** (`0.4672` margin) | `restart_only` · MRL PASS (`--json-model-override-args`) |

## Key Findings

1. **8 GiB floor:** `llama.cpp Q4_K_M` (`1×8k`, `q8_0` KV) fits strictly inside an 8 GiB card (`6.61 GiB` peak, `6,900 MiB` declared GPU reservation under Keystone's `7,168 MiB` managed limit) with `0.9903` mean cosine parity vs. BF16 and a `5 s` warm start. `vLLM AWQ-INT4` (`4k`, `cuda_graphs: false`) drops physical peak VRAM to `5.82 GiB` and adds Matryoshka truncation, at `0.9728` cosine parity.
2. **12 GiB tradeoff (fidelity vs. batching & parking):** `llama.cpp Q8_0` (`10.34 GiB` peak) is near-lossless vs. BF16 (`0.9996` cosine, `0.4671` vs. `0.4674` retrieval margin). `vLLM AWQ-INT4` (`7.75 GiB` peak, `16k` ctx) trades cosine parity (`0.9729`) for `2.9×` higher short-text batch throughput (`119.7` vs. `41.5 inp/s` at `32t × 64`), Matryoshka `dimensions` support, and `deep` parking (`432 MiB` parked, `10 s` auto-wake).
3. **Full 32k BF16 requires 24 GiB+:** At `32,768` context, one full sequence needs `4.5 GiB` of BF16 KV cache on top of `14.10 GiB` of weights. `vLLM 0.35.0` fits 24 GiB cleanly (`19.41 GiB` peak, `21.76 GiB` startup) and passes `deep` park + wake canary (`476 MiB` parked, `23 s` wake). `SGLang 1.0.1` leads short-text batching (`131.8 inp/s`) and uncached `512t × 16` (`4,494 tok/s`) with `0.9999` cosine parity, but peaks at `22.84 GiB` on startup (tight on 24 GiB, comfortable on 32 GiB+) and uses `residency: restart_only` after `deep` park wake failed on `1.0.1 --is-embedding`.

## Prefix-Cache Note

In the raw `bench/results.json` files for `vllm-bf16-24gib`, `vllm-awq-12gib`, and `sglang-bf16-24gib`, the `batch_size = 1` concurrency sweep reused the 12 prompts from `C1` during `C4` (100% prefix-cache hit in vLLM APC / SGLang RadixAttention: `20,363`, `17,634`, and `28,332 tok/s`) and saw ~50% repeat hits at `C8`/`C16`. All cross-engine comparisons above and in the charts use **uncached** throughput (`batch_size = 16` at `~512` tokens and `32t × 64` short-text batches).

## Regenerate Charts

```bash
uv run --with matplotlib --with pillow python3 comparisons/qwen3-embedding-8b-vram-tiers/make_charts.py
```

Outputs [charts/qwen3-embedding-8b-tiers-light.png](charts/qwen3-embedding-8b-tiers-light.png) and [charts/qwen3-embedding-8b-tiers-dark.png](charts/qwen3-embedding-8b-tiers-dark.png).
