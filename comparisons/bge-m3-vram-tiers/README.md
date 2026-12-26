# BGE-M3 Across 4 and 6 GiB GPUs (`api: embeddings`)

Cross-engine comparison of **BAAI/bge-m3** (`1024`-d dense CLS embeddings, `8,192` native context, MIT license) measured live through **Keystone `0.6.0`** (`POST /v1/embeddings`) on `1× NVIDIA GeForce RTX 3090 24 GB` (Ubuntu 24.04.5 LTS, Driver `595.112.07`, CUDA `13.2`) on `2026-12-26`.

Every concurrency prompt uses a unique per-request prefix, so all throughput numbers below are **100% uncached**. Upstream `BAAI/bge-m3` ships `pytorch_model.bin` only; the vLLM recipe serves our bit-exact `safetensors` repack ([`shardiolabs/bge-m3-safetensors`](https://huggingface.co/shardiolabs/bge-m3-safetensors), `391/391` tensors, `max_abs_diff == 0.0`, rebuild script in [vllm/bge-m3-6gib/convert/convert_bge_m3_safetensors.py](../../vllm/bge-m3-6gib/convert/convert_bge_m3_safetensors.py)).

![BGE-M3 Across 4 & 6 GiB GPUs](charts/bge-m3-tiers-light.png)

## Summary Matrix

| Tier (Keystone default) | Recipe | Engine & Weights | VRAM (Idle / Peak) | Keystone Admission | Context | Short batch (`36t × 64`) | Uncached batched (`~747t × 16 C4`) | Cosine vs. vLLM (`8/8` retrieval) | Parking |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| **4 GiB** | [llamacpp/bge-m3-q8_0-4gib](../../llamacpp/bge-m3-q8_0-4gib/) | `llama.cpp 1.2.0-dev` (`a08d6ab`), `Q8_0` (`0.59 GiB`) | **`0.91 / 0.94 GiB`** | `2.34 GiB` (`<= 3.00`) | `2×8k` | `186.8 inp/s` | `30,557 tok/s` | `0.999369` (`0.2282` margin) | `restart_only` |
| **4 GiB** | [llamacpp/bge-m3-fp16-4gib](../../llamacpp/bge-m3-fp16-4gib/) | `llama.cpp 1.2.0-dev` (`a08d6ab`), `FP16` (`1.08 GiB`) | `1.20 / 1.25 GiB` | `2.93 GiB` (`<= 3.00`) | `2×8k` | `175.7 inp/s` | `30,338 tok/s` | **`0.999987`** (`0.2270` margin) | `restart_only` |
| **6 GiB** | [vllm/bge-m3-6gib](../../vllm/bge-m3-6gib/) | `vLLM 0.35.0`, lossless `safetensors` (`2.12 GiB`) | `1.53 / 1.72 GiB` | `4.96 GiB` (`<= 5.00`) | `8k` | **`351.7 inp/s`** | **`69,781 tok/s`** | `1.000000` ref (`0.2264` margin) | **`deep` park (`428 MiB`, `6 s` wake)** |

## Key Findings

1. **Sub-1 GiB physical floor:** `llama.cpp Q8_0` peaks at just **`0.94 GiB`** (`0.91 GiB` idle) with `0.999369` cosine vs. vLLM; `llama.cpp FP16` peaks at **`1.25 GiB`** with **`0.999987`** cosine (five nines) — both fit strict **4 GiB** GPUs (`<= 3.00 GiB` default managed limit) at `30.3k–30.6k tok/s`.
2. **vLLM hits 72.7k tok/s uncached inside 1.72 GiB physical VRAM:** `vLLM 0.35.0` runs **2.3× faster** than `llama.cpp` at `C4` (**`69,781 tok/s`**; **`72,731 tok/s`** at `C8`), doubles short-text batching (`351.7` vs. `175.7 inp/s`), fits strict **6 GiB** default admission (`4.96 GiB <= 5.00 GiB`), and deep-parks to **`428 MiB`** with **`6 s`** auto-wake.
3. **SGLang 1.0.1 note:** `SGLang 1.0.1` (`--is-embedding`) failed to pass the embedding readiness probe on `XLMRobertaModel` (`BAAI/bge-m3`) during live testing on the same RTX 3090 host (`launch_failed`), so no SGLang BGE-M3 recipe is published.

## Regenerate Charts

```bash
uv run --with matplotlib --with pillow python3 comparisons/bge-m3-vram-tiers/make_charts.py
```

Outputs [charts/bge-m3-tiers-light.png](charts/bge-m3-tiers-light.png) and [charts/bge-m3-tiers-dark.png](charts/bge-m3-tiers-dark.png).
