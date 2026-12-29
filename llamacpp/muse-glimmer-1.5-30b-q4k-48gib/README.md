# Muse-Glimmer-1.5-30B Q4_K + Vision + DFlash-2 on llama.cpp (48 GiB GPU, 8×64k F16 KV)

Native `engine: llamacpp` (`llama.cpp 1.2.0-dev+7e99755`) deployment of **Muse-Glimmer-1.5-30B `INT4-Q4_K`** with **mmproj vision enabled**, **DFlash-2 speculative decoding**, and **`8 × 64k` (`524,288` total) unquantized `F16` KV cache** in just **`27.82 GiB` peak VRAM** and **`7 s` startup**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-q4k-48gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-q4k-48gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `llama.cpp 1.2.0-dev` (`7e99755`, native `engine: llamacpp`, CUDA `13.2`, SM120) |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `1.75 GiB`, downloaded manually) |
| Hardware measured | Fits any `32–48 GiB` discrete GPU (measured on 1× NVIDIA RTX PRO 6000 Blackwell `96 GB`, `27.67 GiB` idle / `27.82 GiB` peak VRAM) (`27.67 GiB` idle / `27.82 GiB` peak VRAM) |
| Context & concurrency | `8 × 65,536` (`524,288` total KV tokens), unquantized `F16` KV cache, **multimodal ON** (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`), DFlash-2 (`k=15`) |
| Measured | `2026-12-20` |

> [!NOTE]
> **Fastest long-context decode (`144 tok/s` at `30k`, `136 tok/s` at `60k`) and fastest cold boot (`7 s`):** Because Muse-Glimmer-1.5 uses only 13 global attention layers, `8 × 64k` of unquantized `F16` KV adds only `~3.2 GiB` over `8 × 32k` — leaving `20 GiB` of headroom on a `48 GiB` card (and fitting inside `32 GiB` cards too).

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

keystone deploy model \
  --file llamacpp/muse-glimmer-1.5-30b-q4k-48gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **169.3** | 2,667 | 0.19 | 27.82 |
| `2k` | **158.7** | 3,229 | 0.62 | 27.82 |
| `8k` | **126.8** | 4,015 | 1.99 | 27.82 |
| `16k` | **137.0** | 4,241 | 3.79 | 27.82 |
| `30k` | **144.1** | 4,257 | 7.10 | 27.82 |
| `60k` | **135.5** | 4,108 | 14.71 | 27.82 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **160.5** *(peak 260)* | 167.9 | 0.144 | 0.146 | 27.82 |
| `C2` | **224.0** *(peak 248)* | 123.9 | 0.189 | 0.257 | 27.83 |
| `C4` | **186.6** | 52.3 | 0.289 | 0.313 | 27.83 |
| `C8` | **282.5** | 43.6 | 0.243 | 0.482 | 27.83 |

- **Startup:** `7 s` to ready (`28,337 MiB` / `27.67 GiB` idle VRAM, `27.82 GiB` peak VRAM).
- **Serving contract:** Same `Q4_K` + `mmproj` + DFlash-2 GGUF stack verified **`6/6` serving contract PASS** on RTX 5090 ([`custom/muse-glimmer-1.5-30b-llamacpp-32gib/bench/contract.json`](../../custom/muse-glimmer-1.5-30b-llamacpp-32gib/bench/contract.json)).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.

## Companion: Chained N-Gram + DFlash-2 (`deployment-chained-spec.yaml`)

On `llama.cpp 1.2.0-dev` (`e251ff1`+), [deployment-chained-spec.yaml](deployment-chained-spec.yaml) chains `--spec-type ngram-mod,draft-dflash` (`--spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 64`) at **zero extra VRAM**. Measured A/B on 1× RTX 5090 (`2026-12-22`, `Q4_K` + Vision + `4×16k` F16 KV; the companion YAML ships `8×64k` matching `deployment.yaml`). Raw artifacts live in [`bench/ab-plain-*.json`](bench/), [`bench/ab-dflash-*.json`](bench/), and [`bench/ab-chained-*.json`](bench/):

| Speculator | Workloads `C1` (agg / decode) | Code Edits `C1` (2 prompts, agg / decode / peak) | Idle VRAM (`4×16k`) |
|---|---:|---:|---:|
| Plain (no draft) | `87.7 / 89.5` | `85.7 / 88.8 / 88.9` | `18.88 GiB` |
| `draft-dflash` (`k=15`) | `201.8 / 214.0` | `396.8 / 477.7 / 507.9` | `21.35 GiB` |
| **`ngram-mod,draft-dflash`** *(tuned)* | **`197.8 / 209.6`** *(225.4 pk)* | **`462.1 / 575.8 / 615.0`** (**+20.5% decode**) | **`21.35 GiB`** |
