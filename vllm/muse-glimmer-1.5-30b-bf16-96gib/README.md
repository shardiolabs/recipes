# Muse-Glimmer-1.5-30B BF16 + DFlash-2 on vLLM (96 GiB GPU)

Unquantized **`BF16`** deployment of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, Apache 2.0) on **vLLM `0.35.0`** with the unquantized **BF16 DFlash-2 assistant drafter**, `131k` context, and `BF16` KV cache for `96+ GiB` GPUs.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-muse-glimmer-1.5-30b-bf16-96gib`) marked `outside_keystone`: Requires a vLLM PR #75696 build and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-bf16-96gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `vLLM 0.35.0` (with `muse_glimmer` `VocabParallelEmbedding` fix), `flashinfer 0.7.7`, CUDA `13.2`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-assistant` @ `f8417c127ef82fd30337acd210ea2a89c9f9f65c` (Apache 2.0, downloaded manually) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell `96 GB` (`82.97 GiB` idle / `86.32 GiB` peak VRAM) (`82.97 GiB` idle / `86.32 GiB` peak VRAM) |
| Context & concurrency | `131,072` context, `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, `memory: {request: 84GiB}`, `language_model_only: true` |
| Measured | `2026-12-20` |

> [!NOTE]
> **BF16 reference baseline:** Zero weight or KV quantization (`56 GiB` target + `3.5 GiB` BF16 drafter + `26 GiB` KV). For `3×` higher throughput on Blackwell with 4-bit weights, use [`vllm/muse-glimmer-1.5-30b-nvfp4-80gib`](../muse-glimmer-1.5-30b-nvfp4-80gib/).

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-assistant

keystone engine add /path/to/vllm-0.35 --name vllm --deep-park disabled \
  --approve-option=--speculative-config --approve-path /home/me/drafters \
  --env MAX_JOBS=8 --env FLASHINFER_NVCC_THREADS=1 \
  --env VLLM_ENGINE_READY_TIMEOUT_S=900 --env VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0

keystone deploy model \
  --file vllm/muse-glimmer-1.5-30b-bf16-96gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **67.7** | 2,830 | 0.17 | 83.89 |
| `2k` | **61.6** | 5,227 | 0.39 | 83.89 |
| `8k` | **60.7** | 6,268 | 1.28 | 85.71 |
| `16k` | **59.6** | 6,306 | 2.54 | 86.32 |
| `30k` | **54.4** | 6,173 | 4.89 | 86.32 |
| `60k` | **39.5** | 5,796 | 10.46 | 86.32 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **80.7** *(peak 115)* | 80.9 | 0.144 | 0.145 | 86.32 |
| `C2` | **128.1** *(peak 155)* | 70.2 | 0.172 | 0.173 | 86.32 |
| `C4` | **215.4** | 74.4 | 0.218 | 0.219 | 86.32 |
| `C8` | **322.2** | 65.6 | 0.332 | 0.333 | 86.32 |

- **Startup:** `256 s` to ready (`84,965 MiB` / `82.97 GiB` idle VRAM, `86.32 GiB` peak VRAM).
- **Serving contract:** Uses the same vLLM `0.35.0` `muse_glimmer` reasoning and tool-call parsers verified `6/6` on the NVFP4 tier.

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
