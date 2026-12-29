# Muse-Glimmer-1.5-30B BF16 on TensorFold (80–96 GiB GPU)

Unquantized **`BF16`** deployment of **Muse-Glimmer-1.5-30B** on **TensorFold PR `#10942`** (`69cef4eb28` on `1.4.7`, `--no-drafts`, `65k` context, `C8`) in **`60.93 GiB` peak VRAM** — `25–30 GiB` leaner than vLLM/SGLang BF16, fitting on `80 GiB` GPUs as well as `96 GiB` cards.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/tensorfold-muse-glimmer-1.5-30b-bf16-96gib`) marked `outside_keystone`: Requires TensorFold PR #10942 (commit 69cef4eb28) built from source with Zig 0.17.0; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-tensorfold --path tensorfold
keystone bundle show shardio-tensorfold/shardio/tensorfold-muse-glimmer-1.5-30b-bf16-96gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `TensorFold 1.4.7` + PR `#10942` (`69cef4eb28`, Zig `0.17.0`, `-Doptimize=ReleaseFast -Dsm=120`), CUDA `13.2` |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (Apache 2.0) |
| Hardware measured | Fits `80 / 96 / 128 GiB` GPUs (measured on 1× NVIDIA RTX PRO 6000 Blackwell `96 GB`, `60.93 GiB` peak VRAM) (`60.37 GiB` idle / `60.93 GiB` peak VRAM) |
| Context & concurrency | `65,536` context, `max_concurrent_requests: 8`, `--no-drafts`, `60.37 GiB` idle / `60.93 GiB` peak VRAM |
| Measured | `2026-12-20` |

> [!NOTE]
> **Why `--no-drafts`:** TensorFold PR `#10942` currently rejects the BF16 `Muse-Glimmer-1.5-30B-assistant` drafter. Even without drafting, PR `#10942`'s FlashAttention-2 MMA kernel runs **`5.5×` faster at `8k`** than stock TensorFold `1.4.7` (`23.1` vs `4.2 tok/s`) and scales linearly to `157 tok/s` at `C8` in just `60.93 GiB` VRAM.

## Quickstart

```bash
keystone engine add /path/to/tensorfold --name tensorfold

keystone deploy model \
  --file tensorfold/muse-glimmer-1.5-30b-bf16-96gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **24.8** | 1,975 | 0.25 | 60.38 |
| `2k` | **23.8** | 3,750 | 0.54 | 60.38 |
| `8k` | **23.1** | 4,628 | 1.72 | 60.38 |
| `16k` | **22.4** | 4,388 | 3.66 | 60.38 |
| `30k` | **21.1** | 3,988 | 7.58 | 60.38 |
| `60k` | **18.0** | 3,292 | 18.48 | 60.93 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **24.6** | 24.8 | 0.216 | 0.217 | 60.38 |
| `C2` | **47.2** | 23.8 | 0.217 | 0.313 | 60.39 |
| `C4` | **88.4** | 22.4 | 0.312 | 0.316 | 60.39 |
| `C8` | **156.6** | 19.9 | 0.508 | 0.512 | 60.40 |

- **Startup:** `129 s` to ready (`61,817 MiB` / `60.37 GiB` idle VRAM, `60.93 GiB` peak VRAM).
- **Serving contract:** Same TensorFold PR `#10942` runtime (`4/6` on INT4: `thinking_on`, `thinking_off`, `tool_call`, `long_context_retrieval` PASS; `json_schema` unsupported).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
