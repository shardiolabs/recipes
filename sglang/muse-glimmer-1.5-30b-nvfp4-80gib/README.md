# Muse-Glimmer-1.5-30B NVFP4 + Vision + DFlash-2 on SGLang (80+ GiB Blackwell GPU)

Full `262,144`-token multimodal deployment of **Muse-Glimmer-1.5-30B NVFP4** on **SGLang** (PR `#59492`, commit `fe4a794a`) with **ViT-G/14 vision enabled**, **DFlash-2 speculative decoding**, and unquantized **`BF16` KV cache** for `80–96 GiB` Blackwell GPUs.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/sglang-muse-glimmer-1.5-30b-nvfp4-80gib`) marked `outside_keystone`: Requires SGLang PR #59492 built from source and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle show shardio-sglang/shardio/sglang-muse-glimmer-1.5-30b-nvfp4-80gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `SGLang 1.0.x` (PR `#59492` commit `fe4a794aaf70`), `torch 2.15.0+cu134`, `flashinfer-cubin 0.7.7`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (Apache 2.0, downloaded manually) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell `96 GB` (`77.21 GiB` idle / `80.15 GiB` peak VRAM; covers `80–128 GiB` GPUs) (`77.21 GiB` idle / `80.15 GiB` peak VRAM) |
| Context & concurrency | `262,144` context, `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, `memory: {request: 76GiB}`, **multimodal ON** |
| Measured | `2026-12-20` |

> [!NOTE]
> First cold start (`880 s`) included one-time FlashInfer `0.7.7` JIT compilation; subsequent warm starts with cached kernels take `~211 s` (as measured on the 48 GiB tier). Sustains `134.4 tok/s` decode at `60k` and `555 tok/s` median (`571 tok/s` peak) at `C8` with `90 ms` p50 TTFT.

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

keystone engine add /path/to/sglang-muse --name sglang --deep-park disabled \
  --approve-option=--speculative-draft-model-path --approve-path /home/me/drafters

keystone deploy model \
  --file sglang/muse-glimmer-1.5-30b-nvfp4-80gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **154.4** | 4,658 | 0.11 | 77.74 |
| `2k` | **156.2** | 5,836 | 0.35 | 77.74 |
| `8k` | **136.4** | 6,139 | 1.30 | 79.53 |
| `16k` | **121.6** | 6,001 | 2.67 | 80.14 |
| `30k` | **134.7** | 5,911 | 5.12 | 80.14 |
| `60k` | **134.4** | 5,575 | 10.87 | 80.15 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **153.7** *(peak 270)* | 153.9 | 0.058 | 0.059 | 80.15 |
| `C2` | **274.2** *(peak 293)* | 142.9 | 0.067 | 0.079 | 80.15 |
| `C4` | **404.2** *(peak 424)* | 110.9 | 0.073 | 0.075 | 80.15 |
| `C8` | **555.3** *(peak 571)* | 81.7 | 0.090 | 0.101 | 80.15 |

- **Startup:** `880 s` to ready (`79,059 MiB` / `77.21 GiB` idle VRAM, `80.15 GiB` peak VRAM).
- **Serving contract:** Same SGLang PR `#59492` NVFP4 + Vision + DFlash-2 stack verified **`6/6` serving contract PASS** on RTX 5090.

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
