# Muse-Glimmer-1.5-30B NVFP4 + Vision + DFlash-2 on SGLang (48 GiB Blackwell GPU)

Multimodal `48 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** on **SGLang** (PR `#59492`, commit `fe4a794a`) with **ViT-G/14 vision enabled**, **DFlash-2 speculative decoding**, and unquantized **`BF16` KV cache** (`131k` context, `C8`).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/sglang-muse-glimmer-1.5-30b-nvfp4-48gib`) marked `outside_keystone`: Requires SGLang PR #59492 built from source and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle show shardio-sglang/shardio/sglang-muse-glimmer-1.5-30b-nvfp4-48gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `SGLang 1.0.x` (PR `#59492` commit `fe4a794aaf70`), `torch 2.15.0+cu134`, `flashinfer-cubin 0.7.7`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (Apache 2.0, downloaded manually) |
| Hardware measured | Projected `48 GiB` Blackwell fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell `96 GB`, `45.85 GiB` idle / `48.71 GiB` peak; trim `--mem-fraction-static` by ~1 GiB on strict 48 GiB cards) (`45.85 GiB` idle / `48.71 GiB` peak VRAM) |
| Context & concurrency | `131,072` context, `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, `memory: {request: 45GiB}`, **multimodal ON** |
| Measured | `2026-12-20` |

> [!NOTE]
> **Lowest concurrent TTFT and flattest long-context decode (`154 → 123 tok/s` at `60k`) with vision ON:** SGLang holds `59–104 ms` p50 TTFT across `C1–C8` and beats vLLM by **`+62.7%`** at `60k` decode (`123` vs `75.4 tok/s`), while keeping the full multimodal vision encoder active.

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

keystone engine add /path/to/sglang-muse --name sglang --deep-park disabled \
  --approve-option=--speculative-draft-model-path --approve-path /home/me/drafters

keystone deploy model \
  --file sglang/muse-glimmer-1.5-30b-nvfp4-48gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **154.5** | 4,673 | 0.11 | 46.31 |
| `2k` | **164.4** | 5,893 | 0.35 | 46.31 |
| `8k` | **134.9** | 6,119 | 1.30 | 48.10 |
| `16k` | **123.9** | 6,057 | 2.65 | 48.71 |
| `30k` | **132.1** | 5,897 | 5.11 | 48.71 |
| `60k` | **122.7** | 5,560 | 10.89 | 48.71 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **166.8** *(peak 277)* | 167.0 | 0.059 | 0.060 | 48.71 |
| `C2` | **266.3** *(peak 281)* | 140.1 | 0.067 | 0.082 | 48.71 |
| `C4` | **408.4** *(peak 419)* | 113.4 | 0.071 | 0.073 | 48.71 |
| `C8` | **536.7** *(peak 554)* | 78.9 | 0.104 | 0.106 | 48.71 |

- **Startup:** `211 s` to ready (`46,955 MiB` / `45.85 GiB` idle VRAM, `48.71 GiB` peak VRAM).
- **Serving contract:** Same SGLang PR `#59492` NVFP4 + Vision + DFlash-2 stack verified **`6/6` serving contract PASS** on RTX 5090 ([`sglang/muse-glimmer-1.5-30b-nvfp4-32gib/bench/contract.json`](../../sglang/muse-glimmer-1.5-30b-nvfp4-32gib/bench/contract.json)).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
