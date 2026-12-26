# Qwen3-Embedding-0.6B Across 4, 6, and 8 GiB GPUs (`api: embeddings`)

Cross-engine and cross-tier comparison of **Qwen/Qwen3-Embedding-0.6B** (`1024`-d, Matryoshka `32`–`1024`, `32k` native context) measured live through **Keystone `0.6.0`** (`POST /v1/embeddings`) on `1× NVIDIA GeForce RTX 3090 24 GB` (Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) on `2026-12-26`.

Every concurrency prompt uses a unique per-request prefix, so all throughput numbers below are **100% uncached**. Every recipe is classified by the smallest GPU VRAM tier whose **default Keystone managed limit** (`max(8%, 1 GiB)` free reserve: `3.00 GiB` on 4 GiB, `5.00 GiB` on 6 GiB, `7.00 GiB` on 8 GiB) admits its declared GPU / startup reservation.

![Qwen3-Embedding-0.6B Across 4, 6 & 8 GiB GPUs](charts/qwen3-embedding-0.6b-tiers-light.png)

## Summary Matrix

| Tier (Keystone default) | Recipe | Engine & Weights | VRAM (Idle / Peak) | Keystone Admission | Context | Short batch (`32t × 64`) | Uncached batched (`512t × 16 C4`) | Cosine vs. BF16 (`8/8` retrieval) | Parking / MRL |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| **4 GiB** | [llamacpp/qwen3-embedding-0.6b-q8_0-4gib](../../llamacpp/qwen3-embedding-0.6b-q8_0-4gib/) | `llama.cpp 1.2.0-dev` (`a08d6ab`), `Q8_0` (`0.60 GiB`) | **`2.23 / 2.25 GiB`** | `2.34 GiB` (`<= 3.00`) | `2×8k` | `99.5 inp/s` | `23,098 tok/s` | `0.99906` (`0.3777` margin) | `restart_only` · native `1024`-d |
| **4 GiB** | [llamacpp/qwen3-embedding-0.6b-f16-4gib](../../llamacpp/qwen3-embedding-0.6b-f16-4gib/) | `llama.cpp 1.2.0-dev` (`a08d6ab`), `F16` (`1.12 GiB`) | `2.78 / 2.85 GiB` | `2.93 GiB` (`<= 3.00`) | `2×8k` | `88.2 inp/s` | `26,867 tok/s` | **`0.99975`** (`0.3755` margin) | `restart_only` · native `1024`-d |
| **6 GiB** | [vllm/qwen3-embedding-0.6b-bf16-6gib](../../vllm/qwen3-embedding-0.6b-bf16-6gib/) | `vLLM 0.35.0`, official `BF16` (`1.11 GiB`) | `3.51 / 3.61 GiB` | `4.96 GiB` (`<= 5.00`) | `16k` | `315.5 inp/s` | `42,795 tok/s` | **`0.99989`** (`0.3753` margin) | **`deep` park (`440 MiB`, `3 s` wake)** · MRL PASS |
| **8 GiB** | [vllm/qwen3-embedding-0.6b-bf16-8gib](../../vllm/qwen3-embedding-0.6b-bf16-8gib/) | `vLLM 0.35.0`, official `BF16` (`1.11 GiB`) | `5.31 / 5.41 GiB` | `6.91 GiB` (`<= 7.00`) | `32k` | **`374.5 inp/s`** | `44,767 tok/s` | `1.00000` ref (`0.3757` margin) | **`deep` park (`440 MiB`, `3 s` wake)** · MRL PASS |
| **8 GiB** | [sglang/qwen3-embedding-0.6b-bf16-8gib](../../sglang/qwen3-embedding-0.6b-bf16-8gib/) | `SGLang 1.0.1`, official `BF16` (`1.11 GiB`) | `6.37 / 6.67 GiB` | `6.91 GiB` (`<= 7.00`) | `32k` | `278.2 inp/s` | **`46,377 tok/s`** | `0.99984` (`0.3771` margin) | `restart_only` · MRL PASS (`--json-model-override-args`) |

## Key Findings

1. **Sub-3 GiB strict 4 GiB floor:** `llama.cpp Q8_0` (`2.25 GiB` peak, `2.34 GiB` declared) and unquantized `F16` (`2.85 GiB` peak, `2.93 GiB` declared) both clear Keystone's `3.00 GiB` default 4 GiB managed limit with `0.9991–0.9997` cosine parity vs. BF16 and `23.1k–26.9k tok/s` uncached.
2. **Official BF16 fits 6–8 GiB with `3 s` deep-park wake:** `vLLM 0.35.0` serves unquantized BF16 at `16k` inside strict **6 GiB** (`3.61 GiB` peak, `4.96 GiB` startup) and full `32k` inside strict **8 GiB** (`5.41 GiB` peak, `6.91 GiB` startup), deep-parking to **`440 MiB`** and auto-waking in **`3 s`** — ideal as an always-available co-resident embedding sidecar.
3. **5× faster than 4B, 10× faster than 8B:** At `512t×16 C4` uncached on RTX 3090, `vLLM 0.6B` hits **`44,767 tok/s`** (`5.1×` [Qwen3-Embedding-4B](../qwen3-embedding-4b-vram-tiers/) `8,727 tok/s`, `10.0×` [Qwen3-Embedding-8B](../qwen3-embedding-8b-vram-tiers/) `4,469 tok/s`) and **`374.5 inp/s`** on short batches (`32t×64`).
4. **SGLang leads peak throughput; vLLM wins latency, VRAM & parking:** `SGLang 1.0.1` edges ahead on peak uncached throughput (**`47,559 tok/s`** at `C8`, `46,377` at `C4`) while still fitting strict 8 GiB (`6.67 GiB` peak), whereas `vLLM 0.35.0` uses `1.26 GiB` less VRAM (`5.41` vs. `6.67 GiB`), leads short-text batching (`374.5` vs. `278.2 inp/s`), maintains bit-exact `1.000000` `base64` parity, and supports `3 s` `deep` parking.

## Regenerate Charts

```bash
uv run --with matplotlib --with pillow python3 comparisons/qwen3-embedding-0.6b-vram-tiers/make_charts.py
```

Outputs [charts/qwen3-embedding-0.6b-tiers-light.png](charts/qwen3-embedding-0.6b-tiers-light.png) and [charts/qwen3-embedding-0.6b-tiers-dark.png](charts/qwen3-embedding-0.6b-tiers-dark.png).
