# Muse-Glimmer-1.5-30B INT4 + DFlash-2 on TensorFold (24–32 GiB GPU)

Lowest-VRAM full-GPU deployment of **Muse-Glimmer-1.5-30B** — **TensorFold PR `#10942`** (`ashhart/TensorFold:feat/muse-glimmer-cuda-int4-dflash2`, commit `69cef4eb28` on `1.4.7`) running `meta-models/Muse-Glimmer-1.5-30B-INT4` (`fractional_q4`, `gs=256`) + **DFlash-2 drafter** at **`65k` context** in just **`17.37 GiB` peak VRAM**, delivering the **highest single-stream concurrency speed of all four engines: `227 tok/s` median (`306 tok/s` peak) at `C1`** (`32.0%` draft acceptance). Includes companion [`deployment-c8-nodraft.yaml`](deployment-c8-nodraft.yaml) (`22.00 GiB` peak, `406 tok/s` at `C8`).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/tensorfold-muse-glimmer-1.5-30b-int4-24gib`) marked `outside_keystone`: Requires TensorFold PR #10942 (commit 69cef4eb28) built from source with Zig 0.17.0 (plus a host-local DFlash-2 drafter path for deployment.yaml); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-tensorfold --path tensorfold
keystone bundle show shardio-tensorfold/shardio/tensorfold-muse-glimmer-1.5-30b-int4-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `TensorFold 1.4.7` + PR `#10942` (`69cef4eb28`, Zig `0.17.0`, `-Doptimize=ReleaseFast -Dsm=120`), CUDA `13.2` |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-INT4` @ `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` @ `1966a87abdb368b106ae19d1382667ecf6d0b928` (Apache 2.0, downloaded manually) |
| Hardware measured | Projected `24 GiB` discrete fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell `96 GB`: `17.37 GiB` peak C1+DFlash-2 / `22.00 GiB` peak C8 plain) (`17.36 GiB` idle / `17.37 GiB` peak VRAM) |
| Context & concurrency | Primary (`deployment.yaml`): `65,536` ctx, `C1`, DFlash-2 (`17.37 GiB` peak) · Companion (`deployment-c8-nodraft.yaml`): `65,536` ctx, `C8`, `--no-drafts` (`22.00 GiB` peak) |
| Measured | `2026-12-20` |

> [!NOTE]
> **Two profiles because PR `#10942` tree drafting is single-stream only:** Combining TensorFold's 16-node DFlash-2 tree drafter with `--parallel > 1` returns `ChainsOnly`. Use [`deployment.yaml`](deployment.yaml) (`17.37 GiB`, `227 tok/s` C1 median, `2.70×` faster than no-draft) for single-user interactive coding, or [`deployment-c8-nodraft.yaml`](deployment-c8-nodraft.yaml) (`22.00 GiB`, `84 → 406 tok/s` across `C1–C8`) for concurrent traffic.
>
> **Why PR `#10942` over stock `1.4.7`:** Stock TensorFold `1.4.7` lacks `fractional_q4` INT4 kernels, DFlash-2 for Muse-Glimmer-1.5, and FlashAttention-2 MMA (stock BF16 drops to `4.2 tok/s` at `8k`; PR `#10942` delivers a `5.5×` speedup at `8k`).

## Quickstart

```bash
# 1. Download the INT4 DFlash-2 drafter
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-INT4-assistant

# 2. Register TensorFold PR #10942
keystone engine add /path/to/tensorfold --name tensorfold \
  --approve-option=--drafter --approve-path /home/me/drafters

# 3. Deploy single-stream DFlash-2 (17.37 GiB peak, 227 tok/s C1):
keystone deploy model \
  --file tensorfold/muse-glimmer-1.5-30b-int4-24gib/deployment.yaml --activate --wait

# Or deploy 8-stream plain INT4 (22.00 GiB peak, 406 tok/s C8):
keystone deploy model \
  --file tensorfold/muse-glimmer-1.5-30b-int4-24gib/deployment-c8-nodraft.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **202.2** | 3,848 | 0.13 | 17.37 |
| `2k` | **155.2** | 4,157 | 0.49 | 17.37 |
| `8k` | **141.3** | 4,269 | 1.87 | 17.37 |
| `16k` | **127.9** | 3,938 | 4.06 | 17.37 |
| `30k` | **103.0** | 3,589 | 8.43 | 17.37 |
| `60k` | **78.1** | 2,993 | 20.27 | 17.37 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **226.9** *(peak 306)* | 231.0 | 0.068 | 0.086 | 17.37 |

- **Startup:** `48 s` to ready (`17,775 MiB` / `17.36 GiB` idle VRAM, `17.37 GiB` peak VRAM).
- **Serving contract:** **Serving contract (`4/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` (`399`), `tool_call` (`get_weather`), and `long_context_retrieval` **PASS**. `json_schema` returns HTTP 400 (structured output not yet implemented in TensorFold); `prefix_cache` hits **`99.7%` cached tokens** and **`9.26×` TTFT speedup** (`2.72 s → 0.29 s`), but turn-2 answer missed the needle (`turn2_answer_has_needle: false`).

### Companion Profile: `C8` Plain INT4 (`deployment-c8-nodraft.yaml`, `--no-drafts`)

Startup: `42 s` (`22.00 GiB` idle / `22.00 GiB` peak VRAM).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **83.9** | 3,488 | 0.14 | 22.00 |
| `2k` | **72.9** | 4,142 | 0.50 | 22.00 |
| `8k` | **67.3** | 4,298 | 1.86 | 22.00 |
| `16k` | **61.1** | 3,982 | 4.03 | 22.00 |
| `30k` | **52.5** | 3,613 | 8.37 | 22.00 |
| `60k` | **37.2** | 2,995 | 20.26 | 22.00 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **84.0** | 85.0 | 0.081 | 0.082 | 22.00 |
| `C2` | **153.7** | 77.4 | 0.066 | 0.127 | 22.00 |
| `C4` | **262.5** | 66.3 | 0.097 | 0.101 | 22.00 |
| `C8` | **406.0** | 51.5 | 0.165 | 0.166 | 22.01 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
