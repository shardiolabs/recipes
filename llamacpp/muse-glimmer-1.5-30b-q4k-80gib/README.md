# Muse-Glimmer-1.5-30B Q4_K + Vision + DFlash-2 on llama.cpp (48–80+ GiB GPU, 8×128k / 1M F16 KV)

Native `engine: llamacpp` (`llama.cpp 1.2.0-dev+7e99755`) deployment holding **`1,048,576` total `F16` KV tokens (`8 × 128k` simultaneous slots)** with **mmproj vision ON** and **DFlash-2 speculative decoding** inside just **`34.32 GiB` peak VRAM** and **`7 s` startup**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-q4k-80gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-q4k-80gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (compatible with `0.5.2`) |
| Engine | `llama.cpp 1.2.0-dev` (`7e99755`, native `engine: llamacpp`, CUDA `13.2`, SM120) |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `1.75 GiB`, downloaded manually) |
| Hardware measured | Fits `48 / 80 / 96 / 128 GiB` GPUs (measured on 1× NVIDIA RTX PRO 6000 Blackwell `96 GB`, `34.17 GiB` idle / `34.32 GiB` peak VRAM) (`34.17 GiB` idle / `34.32 GiB` peak VRAM) |
| Context & concurrency | `8 × 131,072` (`1,048,576` total KV tokens), unquantized `F16` KV cache, **multimodal ON**, DFlash-2 (`k=15`) |
| Measured | `2026-12-20` |

> [!NOTE]
> **1M unquantized `F16` KV tokens in `34.32 GiB`:** Eight concurrent `128k` sessions fit with room to spare on any `48 GiB+` card while maintaining `169 → 135 tok/s` decode up to `60k` context and `7 s` startup.

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

keystone deploy model \
  --file llamacpp/muse-glimmer-1.5-30b-q4k-80gib/deployment.yaml --activate --wait
```

## Measured Performance

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **168.9** | 2,631 | 0.19 | 34.32 |
| `2k` | **158.9** | 3,169 | 0.64 | 34.32 |
| `8k` | **126.2** | 4,022 | 1.98 | 34.32 |
| `16k` | **137.0** | 4,267 | 3.77 | 34.32 |
| `30k` | **144.0** | 4,279 | 7.06 | 34.32 |
| `60k` | **135.2** | 4,114 | 14.69 | 34.32 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **159.9** *(peak 249)* | 167.6 | 0.154 | 0.210 | 34.32 |
| `C2` | **222.0** *(peak 248)* | 123.7 | 0.202 | 0.274 | 34.33 |
| `C4` | **175.7** *(peak 184)* | 50.3 | 0.331 | 0.349 | 34.33 |
| `C8` | **251.7** *(peak 265)* | 40.8 | 0.264 | 0.435 | 34.88 |

- **Startup:** `7 s` to ready (`34,993 MiB` / `34.17 GiB` idle VRAM, `34.32 GiB` peak VRAM).
- **Serving contract:** Same `Q4_K` + `mmproj` + DFlash-2 GGUF stack verified **`6/6` serving contract PASS** on RTX 5090.

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000](../../comparisons/muse-glimmer-1.5-30b-4engines-rtxpro6000/) for the full 4-engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`) quantized and BF16 head-to-head on RTX PRO 6000 Blackwell.
