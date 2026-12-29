# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM (48 GiB Blackwell GPU)

High-throughput `48 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache 2.0) on **vLLM `0.35.0`** with **DFlash-2 speculative decoding** and unquantized **`BF16` KV cache** (`131k` context, `C8`, text-only).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-muse-glimmer-1.5-30b-nvfp4-48gib`) marked `outside_keystone`: Requires a vLLM PR #75696 build and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-nvfp4-48gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `vLLM 0.35.0` (with `muse_glimmer` `VocabParallelEmbedding` fix), `flashinfer 0.7.7`, CUDA `13.2`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (Apache 2.0, downloaded manually) |
| Hardware measured | Projected `48 GiB` Blackwell fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell `96 GB`) (`43.51 GiB` idle / `46.78 GiB` peak VRAM) |
| Context & concurrency | `131,072` context, `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, `memory: {request: 44GiB}`, `language_model_only: true` |
| Measured | `2026-12-20` |

> [!NOTE]
> **Why `language_model_only: true`:** On vLLM `0.35.0`, multimodal warmup allocates a large video encoder profiling buffer and fails EngineCore init on Muse-Glimmer-1.5-30B. Use [`sglang/muse-glimmer-1.5-30b-nvfp4-48gib`](../../sglang/muse-glimmer-1.5-30b-nvfp4-48gib/) or [`llamacpp/muse-glimmer-1.5-30b-q4k-48gib`](../../llamacpp/muse-glimmer-1.5-30b-q4k-48gib/) if you need vision.

## Quickstart

```bash
# 1. Download the pinned DFlash-2 assistant drafter
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 2. Register vLLM 0.35.0
keystone engine add /path/to/vllm-0.35 --name vllm --deep-park disabled \
  --approve-option=--speculative-config --approve-path /home/me/drafters \
  --env MAX_JOBS=8 --env FLASHINFER_NVCC_THREADS=1 \
  --env VLLM_ENGINE_READY_TIMEOUT_S=900 --env VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0

# 3. Deploy
keystone deploy model \
  --file vllm/muse-glimmer-1.5-30b-nvfp4-48gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **203.7** | 6,364 | 0.08 | 44.35 |
| `2k` | **166.3** | 10,969 | 0.19 | 44.35 |
| `8k` | **119.8** | 12,054 | 0.67 | 46.17 |
| `16k` | **122.4** | 12,059 | 1.33 | 46.78 |
| `30k` | **121.8** | 11,539 | 2.62 | 46.78 |
| `60k` | **75.4** | 10,348 | 5.88 | 46.78 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **194.6** *(peak 349)* | 194.8 | 0.058 | 0.058 | 46.78 |
| `C2` | **357.1** *(peak 387)* | 188.5 | 0.073 | 0.082 | 46.78 |
| `C4` | **546.2** *(peak 563)* | 167.2 | 0.113 | 0.116 | 46.78 |
| `C8` | **856.6** | 133.8 | 0.178 | 0.180 | 46.78 |

- **Startup:** `253 s` to ready (`44,553 MiB` / `43.51 GiB` idle VRAM, `46.78 GiB` peak VRAM).
- **Serving contract:** Same vLLM `0.35.0` NVFP4 + DFlash-2 stack verified **`6/6` serving contract PASS** on RTX 5090 ([`vllm/muse-glimmer-1.5-30b-nvfp4-32gib/bench/contract.json`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib/bench/contract.json)).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
