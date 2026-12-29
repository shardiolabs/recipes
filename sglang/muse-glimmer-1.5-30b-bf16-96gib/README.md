# Muse-Glimmer-1.5-30B BF16 + Vision + DFlash-2 on SGLang (96 GiB GPU)

Fastest unquantized **`BF16`** deployment of **Muse-Glimmer-1.5-30B** on **SGLang** (PR `#59492`, commit `fe4a794a`) with **ViT-G/14 vision enabled**, unquantized **BF16 DFlash-2 drafter**, and **`BF16` KV cache** (`131k` context, `C8`) on `96+ GiB` GPUs.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/sglang-muse-glimmer-1.5-30b-bf16-96gib`) marked `outside_keystone`: Requires SGLang PR #59492 built from source and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle show shardio-sglang/shardio/sglang-muse-glimmer-1.5-30b-bf16-96gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `SGLang 1.0.x` (PR `#59492` commit `fe4a794aaf70`), `torch 2.15.0+cu134`, `flashinfer-cubin 0.7.7`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-assistant` @ `f8417c127ef82fd30337acd210ea2a89c9f9f65c` (Apache 2.0, downloaded manually) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell `96 GB` (`85.98 GiB` idle / `90.53 GiB` peak VRAM) (`85.98 GiB` idle / `90.53 GiB` peak VRAM) |
| Context & concurrency | `131,072` context, `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, `memory: {request: 86GiB}`, **multimodal ON** |
| Measured | `2026-12-20` |

> [!NOTE]
> **Wins every BF16 metric over vLLM:** Without the SM120 FP4 Marlin fallback (since weights are native BF16), SGLang beats vLLM across prefill (`6,654` vs `6,306 tok/s`), 60k decode (`60.6` vs `39.5 tok/s`, **`+53.5%`**), `C8` aggregate (`358` vs `322 tok/s`, **`+11.1%`**), and `C8` TTFT (`141 ms` vs `332 ms`, **`-57.6%`**) — while keeping vision ON.

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-assistant

keystone engine add /path/to/sglang-muse --name sglang --deep-park disabled \
  --approve-option=--speculative-draft-model-path --approve-path /home/me/drafters

keystone deploy model \
  --file sglang/muse-glimmer-1.5-30b-bf16-96gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **71.8** | 3,248 | 0.15 | 87.07 |
| `2k` | **63.1** | 5,734 | 0.36 | 87.07 |
| `8k` | **62.6** | 6,644 | 1.20 | 88.76 |
| `16k` | **58.5** | 6,654 | 2.42 | 89.98 |
| `30k` | **55.9** | 6,545 | 4.61 | 89.99 |
| `60k` | **60.6** | 6,155 | 9.86 | 90.53 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **69.1** *(peak 110)* | 69.7 | 0.133 | 0.134 | 89.99 |
| `C2` | **132.4** *(peak 148)* | 70.3 | 0.139 | 0.293 | 89.99 |
| `C4` | **203.8** | 68.3 | 0.137 | 0.146 | 89.99 |
| `C8` | **357.9** | 65.3 | 0.141 | 0.178 | 89.99 |

- **Startup:** `269 s` to ready (`88,047 MiB` / `85.98 GiB` idle VRAM, `90.53 GiB` peak VRAM).
- **Serving contract:** Uses the same SGLang PR `#59492` `muse` reasoning and tool-call parsers verified `6/6` on the NVFP4 tier.

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
