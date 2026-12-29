# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on SGLang (24 GiB Blackwell GPU)

Text-only `24 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache 2.0) on **SGLang** (`PR #59492`) with **DFlash-2 speculative decoding** and **unquantized `BF16` KV cache**.

Passing `--language-model-only` drops the ViT-G/14 vision encoder (`17.39 GB → 15.68 GB` target weights + `2.28 GB` DFlash-2 drafter), allocating a `1.57 GB` hybrid SWA/full `BF16` KV pool (`37,145` full / `29,716` SWA tokens) inside **`22.25 GiB` idle / `23.38 GiB` peak VRAM**. It delivers **`170–150 tok/s`** decode across `0.5k–30k` context, **`393 tok/s` aggregate at `C4`** (`118 tok/s/stream`), **`6/6` serving contract PASS** (including a **`245.8×` RadixAttention prefix-cache speedup**), and **`62 s`** warm-cache startup.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/sglang-muse-glimmer-1.5-30b-nvfp4-24gib`) marked `outside_keystone`: Requires SGLang PR #59492 built from source and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle show shardio-sglang/shardio/sglang-muse-glimmer-1.5-30b-nvfp4-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (native `engine: sglang`; measured via direct loopback `sglang serve`, see note below) |
| Engine | `SGLang` PR `#59492` (`ruanslv/sglang@muse-glimmer-1.5`, commit `fcc3f24381`, installed non-editable), `sglang-kernel 0.4.12`, `flashinfer-python 0.7.8`, `torch 2.15.0`, CUDA `13.0`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (`16.21 GiB`, Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (`1.74 GiB`, Apache 2.0, downloaded manually) |
| Hardware measured | Projected 24 GiB Blackwell discrete fit (measured on 1× NVIDIA GeForce RTX 5090 32 GB with `--mem-fraction-static 0.66` = `21.0 GiB` static pool; `22.25 GiB` idle / `23.38 GiB` peak VRAM) |
| Context & concurrency | `32,768` context (`37,145` full / `29,716` SWA KV tokens), `max_concurrent_requests: 4`, `kv_cache_dtype: bfloat16`, `language_model_only: true` |
| Measured | `2026-12-19` |

> [!NOTE]
> **SM120 KV & GEMM notes:**
> 1. On SM120 (RTX 5090), `--kv-cache-dtype nvfp4` fails during FlashInfer prefill (`AttributeError: 'SWAKVPool' object has no attribute 'get_flashinfer_dequant_workspace_kv_buffer'`). Unquantized `bf16` KV avoids this bug cleanly and preserves full attention precision.
> 2. SGLang PR `#59492` selects `marlin` (`W4A16` dequant) as the FP4 GEMM runner on SM120 rather than native FP4 Tensor Cores, so prefill (`~4,000 tok/s`) trails vLLM (`~9,000 tok/s`) on RTX 5090 while maintaining RadixAttention's ultra-low cached TTFT.
> 3. **Measurement path note:** On the containerized benchmark host, Keystone `0.5.0`'s native SGLang GPU-placement probe returned `placement_observation_failed`, so SGLang measurements were captured directly against the same loopback `sglang serve` process (`127.0.0.1:8105`, authenticated API key) with identical flags to [deployment.yaml](deployment.yaml). On a physical 24 GiB GPU, `--mem-fraction-static 0.85` (or `memory: {request: 20GiB}`) maps to the same static pool size.
> 4. **Tool-calling hardening (`fcc3f24381`):** Set `SGLANG_FORWARD_UNKNOWN_TOOLS=1` (included in the Quickstart below) so doubled/suffixed bare tool names (`read.read`, `bash.command`) return structured tool errors instead of being silently dropped as empty `finish_reason: "stop"` turns. Upstream `MuseGlimmerDetector` at `fcc3f24381` also runs unconditional `json.loads()` on `"type": "string"` parameters (coercing JSON-formatted file contents into dicts/primitives) and can swallow zero-argument calls into `reasoning_content` when `<|eom|>` is omitted; validate coding-agent tool behavior with `tools/chat-contract/verify_chat_contract.py --tool-probes` and use Meta's recommended sampling (`temperature: 1.0`, `top_p: 0.95`, `top_k: 64`, `repetition_penalty: 1.0`).

## Quickstart

```bash
# 1. Download the pinned DFlash-2 assistant drafter
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 2. Install SGLang PR #59492 non-editable and register with Keystone
keystone engine add /path/to/sglang-muse --name sglang --deep-park disabled \
  --approve-option=--speculative-draft-model-path --approve-path /home/me/drafters \
  --env MAX_JOBS=8 --env FLASHINFER_NVCC_THREADS=1 \
  --env SGLANG_FORWARD_UNKNOWN_TOOLS=1

# 3. Deploy (update the drafter path in deployment.yaml first)
keystone deploy model \
  --file sglang/muse-glimmer-1.5-30b-nvfp4-24gib/deployment.yaml --activate --wait
```

## Measured Performance & Serving Contract

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C4`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **170** | 3,784 | 0.129 | 23.4 |
| `2k` | **176** | 4,174 | 0.490 | 23.4 |
| `8k` | **156** | 4,052 | 1.97 | 23.4 |
| `16k` | **129** | 3,931 | 4.07 | 23.4 |
| `30k` | **150** | 3,810 | 7.93 | 23.4 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|
| `C1` | **176** *(peak 300)* | 179 | 0.056 | 23.4 |
| `C2` | **302** *(peak 315)* | 157 | 0.054 | 23.4 |
| `C4` | **393** *(peak 398)* | 118 | 0.077 | 23.4 |

- **Startup:** `62 s` warm-cache start to ready (`22,782 MiB` / `22.25 GiB` idle VRAM, `23.38 GiB` peak VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`245.8×`** TTFT speedup via RadixAttention), and `28k` needle retrieval (**PASS**, `7.74 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the 24 GiB head-to-head against `llama.cpp` and vLLM.
