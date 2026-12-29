# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM (80+ GiB Blackwell GPU)

Full `262,144`-token context deployment of **Muse-Glimmer-1.5-30B NVFP4** on **vLLM `0.35.0`** with **DFlash-2 speculative decoding** and unquantized **`BF16` KV cache** sized for `80–96 GiB` Blackwell GPUs.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-muse-glimmer-1.5-30b-nvfp4-80gib`) marked `outside_keystone`: Requires a vLLM PR #75696 build and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-nvfp4-80gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `vLLM 0.35.0` (with `muse_glimmer` `VocabParallelEmbedding` fix), `flashinfer 0.7.7`, CUDA `13.2`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (Apache 2.0, downloaded manually) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell `96 GB` (covers `80 / 96 / 128 GiB` Blackwell GPUs) (`73.90 GiB` idle / `77.17 GiB` peak VRAM) |
| Context & concurrency | `262,144` context, `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, `memory: {request: 74GiB}`, `language_model_only: true` |
| Measured | `2026-12-20` |

> [!NOTE]
> Gives the full `262k` context window with unquantized `BF16` KV cache in `77.17 GiB` peak VRAM, delivering `12,088 tok/s` peak prefill (`2.62 s` TTFT at 30k, `5.84 s` at 60k) and `793 tok/s` median (`830 tok/s` peak) at `C8`.

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

keystone engine add /path/to/vllm-0.35 --name vllm --deep-park disabled \
  --approve-option=--speculative-config --approve-path /home/me/drafters \
  --env MAX_JOBS=8 --env FLASHINFER_NVCC_THREADS=1 \
  --env VLLM_ENGINE_READY_TIMEOUT_S=900 --env VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0

keystone deploy model \
  --file vllm/muse-glimmer-1.5-30b-nvfp4-80gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **203.7** | 6,682 | 0.07 | 74.74 |
| `2k` | **165.6** | 11,074 | 0.18 | 74.74 |
| `8k` | **119.3** | 12,037 | 0.66 | 76.57 |
| `16k` | **122.4** | 12,088 | 1.32 | 77.17 |
| `30k` | **121.8** | 11,551 | 2.62 | 77.17 |
| `60k` | **75.5** | 10,353 | 5.84 | 77.17 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **194.7** *(peak 349)* | 194.7 | 0.056 | 0.057 | 77.17 |
| `C2` | **352.1** *(peak 442)* | 203.7 | 0.076 | 0.079 | 77.17 |
| `C4` | **553.6** *(peak 566)* | 177.0 | 0.114 | 0.120 | 77.17 |
| `C8` | **793.1** *(peak 830)* | 133.6 | 0.186 | 0.201 | 77.17 |

- **Startup:** `190 s` to ready (`75,673 MiB` / `73.90 GiB` idle VRAM, `77.17 GiB` peak VRAM).
- **Serving contract:** Same vLLM `0.35.0` NVFP4 + DFlash-2 stack verified **`6/6` serving contract PASS** on RTX 5090 ([`vllm/muse-glimmer-1.5-30b-nvfp4-32gib/bench/contract.json`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib/bench/contract.json)).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
