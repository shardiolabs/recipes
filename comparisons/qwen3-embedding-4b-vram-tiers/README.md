# Qwen3-Embedding-4B Across 6, 8, 12, 16, and 24 GiB GPUs (`api: embeddings`)

Cross-engine and cross-tier comparison of **Qwen/Qwen3-Embedding-4B** (`2560`-d, Matryoshka `32`–`2560`, `32k` native context) measured live through **Keystone `0.6.0`** (`POST /v1/embeddings`) on `1× NVIDIA GeForce RTX 3090 24 GB` (Ubuntu 24.04.5 LTS, Driver `595.99.02`, CUDA `13.2`) on `2026-12-26`.

Every concurrency prompt uses a unique per-request prefix, so all throughput numbers below are **100% uncached**. Every recipe is classified by the smallest GPU VRAM tier whose **default Keystone managed limit** (`max(8%, 1 GiB)` free reserve: `5.00 GiB` on 6 GiB, `7.00 GiB` on 8 GiB, `11.00 GiB` on 12 GiB, `~14.71 GiB` on 16 GiB, `~22.08 GiB` on 24 GiB) admits its declared GPU / startup reservation.

![Qwen3-Embedding-4B Across 6, 8, 12, 16 & 24 GiB GPUs](charts/qwen3-embedding-4b-tiers-light.png)

## Summary Matrix

| Tier (Keystone default) | Recipe | Engine & Weights | VRAM (Idle / Peak) | Keystone Admission | Context | Short batch (`32t × 64`) | Uncached batched (`512t × 16 C4`) | Cosine vs. BF16 (`8/8` retrieval) | Parking / MRL |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| **6 GiB** | [llamacpp/qwen3-embedding-4b-q4km-6gib](../../llamacpp/qwen3-embedding-4b-q4km-6gib/) | `llama.cpp 1.2.0-dev` (`9835ebd`), `Q4_K_M` (`2.33 GiB`) | `4.79 / 4.87 GiB` | `4.98 GiB` (`<= 5.00`) | `2×8k` | `64.3 inp/s` | `7,681 tok/s` | **`0.9857`** (`0.4142` margin) | `restart_only` · native `2560`-d |
| **8 GiB** *(companion)* | [vllm/qwen3-embedding-4b-awq-12gib/deployment-8gib.yaml](../../vllm/qwen3-embedding-4b-awq-12gib/deployment-8gib.yaml) | `vLLM 0.35.0`, `AWQ-INT4` (`2.47 GiB`) | **`4.19 / 4.44 GiB`** | `6.33 GiB` (`<= 7.00`) | `8k` | `166.8 inp/s` | `8,409 tok/s` | `0.9605` (`0.3884` margin) | **`deep` park (`477 MiB`, `5 s` wake)** · MRL PASS |
| **8 GiB** | [llamacpp/qwen3-embedding-4b-q8_0-8gib](../../llamacpp/qwen3-embedding-4b-q8_0-8gib/) | `llama.cpp 1.2.0-dev` (`9835ebd`), `Q8_0` (`3.99 GiB`) | `6.45 / 6.53 GiB` | `6.84 GiB` (`<= 7.00`) | `2×8k` | `57.7 inp/s` | `8,153 tok/s` | **`0.9995`** (`0.4245` margin) | `restart_only` · native `2560`-d |
| **12 GiB** | [vllm/qwen3-embedding-4b-awq-12gib](../../vllm/qwen3-embedding-4b-awq-12gib/) | `vLLM 0.35.0`, `AWQ-INT4` (`2.47 GiB`) | `5.36 / 5.61 GiB` | `8.28 GiB` (`<= 11.00`) | `16k` | **`173.0 inp/s`** | `8,422 tok/s` | `0.9605` (`0.3884` margin) | **`deep` park (`477 MiB`, `6 s` wake)** · MRL PASS |
| **16 GiB** | [vllm/qwen3-embedding-4b-bf16-16gib](../../vllm/qwen3-embedding-4b-bf16-16gib/) | `vLLM 0.35.0`, official `BF16` (`7.49 GiB`) | `10.39 / 10.64 GiB` | `12.19 GiB` (`<= 14.71`) | `16k` | `163.8 inp/s` | **`8,737 tok/s`** | **`0.99993`** (`0.4240` margin) | **`deep` park (`497 MiB`, `15 s` wake)** · MRL PASS |
| **24 GiB** | [vllm/qwen3-embedding-4b-bf16-24gib](../../vllm/qwen3-embedding-4b-bf16-24gib/) | `vLLM 0.35.0`, official `BF16` (`7.49 GiB`) | `12.64 / 12.87 GiB` | `14.92 GiB` (`<= 22.08`) | `32k` | `163.1 inp/s` | `8,727 tok/s` | `1.0000` ref (`0.4237` margin) | **`deep` park (`497 MiB`, `15 s` wake)** · MRL PASS |
| **24 GiB** | [sglang/qwen3-embedding-4b-bf16-24gib](../../sglang/qwen3-embedding-4b-bf16-24gib/) | `SGLang 1.0.1`, official `BF16` (`7.49 GiB`) | `14.27 / 14.95 GiB` | `14.92 GiB` (`<= 22.08`) | `32k` | `142.9 inp/s` | `8,645 tok/s` | **`0.99986`** (`0.4237` margin) | `restart_only` · MRL PASS (`--json-model-override-args`) |

## Key Findings

1. **6 GiB strict floor:** `llama.cpp Q4_K_M` (`2×8k`, `4.87 GiB` / `4,991 MiB` peak, `5,100 MiB` / `4.98 GiB` declared GPU reservation) fits under Keystone's `5,120 MiB` (`5.00 GiB`) default 6 GiB managed limit with **`0.9857`** mean cosine vs. BF16 (`+0.0252` higher than AWQ-INT4) and `7,681 tok/s` uncached.
2. **8 GiB choice (vector parity vs. MRL & parking):** `llama.cpp Q8_0` (`6.53 GiB` peak, `6.84 GiB` declared `<= 7.00 GiB`) achieves near-lossless **`0.9995`** cosine vs. BF16 inside 8 GiB. The companion `vLLM AWQ-INT4` (`8k` ctx, **`4.44 GiB`** physical peak, `6.33 GiB` Keystone startup `<= 7.00 GiB`) trades cosine parity (`0.9605`) for **`2.9×`** higher short-text batching (`166.8` vs. `57.7 inp/s`), Matryoshka `dimensions` support, and `477 MiB` / `5 s` `deep` parking. On **12 GiB**, primary `vLLM AWQ-INT4` (`16k`, `5.61 GiB` peak, `8.28 GiB` startup) reaches **`173.0 inp/s`** (`3.0×` vs. `Q8_0`).
3. **Unquantized BF16 drops to 16 GiB (and runs ~2× faster than 8B):** On the same RTX 3090 class, `Qwen3-Embedding-4B` BF16 hits **`8,727–8,737 tok/s`** uncached (`512t×16 C4`) — **`1.95×`** the throughput of [Qwen3-Embedding-8B BF16](../qwen3-embedding-8b-vram-tiers/) (`4,469 tok/s`) — while fitting **16 GiB** default admission at `16k` (`10.64 GiB` peak, `12.19 GiB` startup `<= 14.71 GiB`) and **24 GiB** at full `32k` (`12.87 GiB` peak, `14.92 GiB` startup).
4. **vLLM wins full-32k BF16 on 24 GiB:** `vLLM 0.35.0` uses `2.08 GiB` less VRAM than `SGLang 1.0.1` (`12.87` vs. `14.95 GiB`), leads short-text batching (`163.1` vs. `142.9 inp/s`) and uncached `C4` (`8,727` vs. `8,645 tok/s`), keeps bit-exact `1.000000` float/`base64` parity, and deep-parks to **`497 MiB`** with **`15 s`** auto-wake. `SGLang 1.0.1` edges ahead on single-request long-context prefill (`6,642` vs. `6,491 tok/s` at `8k×4`, `4,053` vs. `3,848 tok/s` at `31k×1`).

## Regenerate Charts

```bash
uv run --with matplotlib --with pillow python3 comparisons/qwen3-embedding-4b-vram-tiers/make_charts.py
```

Outputs [charts/qwen3-embedding-4b-tiers-light.png](charts/qwen3-embedding-4b-tiers-light.png) and [charts/qwen3-embedding-4b-tiers-dark.png](charts/qwen3-embedding-4b-tiers-dark.png).
