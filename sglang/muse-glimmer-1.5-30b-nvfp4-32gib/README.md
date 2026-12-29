# Muse-Glimmer-1.5-30B NVFP4 + Vision + DFlash-2 on SGLang (32 GiB Blackwell GPU)

**Multimodal** `32 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache 2.0) on **SGLang** (`PR #59492`) with **DFlash-2 speculative decoding**, full **ViT-G/14 vision encoder enabled**, and **unquantized `BF16` KV cache**.

Unlike vLLM (whose video encoder warmup OOMs `31.84 GiB`), SGLang fits the full multimodal target (`17.39 GB`), DFlash-2 drafter (`2.30 GB`), and **`107,705` full / `86,164` SWA `BF16` KV tokens** (`4.54 GB` target + `2.06 GB` draft KV) inside **`29.64 GiB` idle / `30.45 GiB` peak VRAM** (`96k` context, `C8`). It delivers **`175–127 tok/s`** decode across `0.5k–60k` context, **`467 tok/s` aggregate at `C8`** with the **lowest concurrent TTFT across all engines (`56–108 ms` p50 across `C1–C8`)**, and **`6/6` serving contract PASS**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/sglang-muse-glimmer-1.5-30b-nvfp4-32gib`) marked `outside_keystone`: Requires SGLang PR #59492 built from source (and optional local DFlash-2 drafter); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle show shardio-sglang/shardio/sglang-muse-glimmer-1.5-30b-nvfp4-32gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (native `engine: sglang`; measured via direct loopback `sglang serve`, see note below) |
| Engine | `SGLang` PR `#59492` (`ruanslv/sglang@muse-glimmer-1.5`, commit `fcc3f24381`, installed non-editable), `sglang-kernel 0.4.12`, `flashinfer-python 0.7.8`, `torch 2.15.0`, CUDA `13.0`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (`16.21 GiB`, Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (`1.74 GiB`, Apache 2.0, downloaded manually) |
| Hardware measured | 1× NVIDIA GeForce RTX 5090 `32 GB` (`--mem-fraction-static 0.86`; `29.64 GiB` idle / `30.45 GiB` peak VRAM) |
| Context & concurrency | `98,304` context (`107,705` full / `86,164` SWA KV tokens), `max_concurrent_requests: 8`, `kv_cache_dtype: bfloat16`, multimodal **ON** |
| Measured | `2026-12-19` |

> [!NOTE]
> **SM120 & container notes:**
> 1. **BF16 KV cache:** On SM120, `--kv-cache-dtype nvfp4` hits a FlashInfer prefill bug in `SWAKVPool`; `bfloat16` KV runs cleanly with `107,705` tokens (`> 98,304` declared context, zero truncation warning).
> 2. **First-boot FlashInfer JIT:** The first boot on an empty FlashInfer cache compiles SM120 `cub_topk.cu` (~8.5 min on 8 parallel jobs); subsequent boots reuse the cache and start in `~60 s`.
> 3. **Measurement path note:** On the containerized benchmark host, Keystone `0.5.0`'s native SGLang GPU-placement probe returned `placement_observation_failed`, so SGLang measurements were captured directly against the same loopback `sglang serve` process (`127.0.0.1:8105`, authenticated API key) with identical flags to [deployment.yaml](deployment.yaml).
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
  --file sglang/muse-glimmer-1.5-30b-nvfp4-32gib/deployment.yaml --activate --wait
```

## Measured Performance & Serving Contract

Measured with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **175** | 3,955 | 0.126 | 30.5 |
| `2k` | **177** | 4,141 | 0.493 | 30.5 |
| `8k` | **148** | 4,051 | 1.97 | 30.5 |
| `16k` | **134** | 3,974 | 4.03 | 30.5 |
| `30k` | **148** | 3,854 | 7.85 | 30.5 |
| `60k` | **127** | 3,618 | 16.7 | 30.5 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **187** | 190 | 0.056 | 0.056 | 30.5 |
| `C2` | **301** *(peak 339)* | 163 | 0.053 | 0.082 | 30.5 |
| `C4` | **399** *(peak 409)* | 113 | 0.074 | 0.076 | 30.5 |
| `C8` | **467** *(peak 471)* | 68.9 | 0.108 | 0.109 | 30.5 |

- **Startup:** `701 s` cold (first-boot `cub_topk` JIT) / `~60 s` cached (`30,348 MiB` / `29.64 GiB` idle VRAM, `30.45 GiB` peak VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`11.96×`** TTFT speedup via RadixAttention), and `28k` needle retrieval (**PASS**, `7.64 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the full 32 GiB head-to-head against `llama.cpp` and vLLM.

## Companion: Multi-User Multimodal (`deployment-multiuser.yaml`, Vision ON)

Measured on 1× NVIDIA GeForce RTX 5090 `32 GB` (`SGLang` PR `#59492` / `a26effc94`, Vision ON, `BF16` KV, `2026-12-22`; raw artifacts live in [`bench/companion-*.json`](bench/)):

| Config (`a26effc94`, Vision ON) | Speculator | Workloads `C1` | Code Edits `C1` (2 prompts, agg / decode) | `C8` agg | `C16` agg |
|---|---|---:|---:|---:|---:|
| [`deployment.yaml`](deployment.yaml) *(at `a26effc94`)* | `DFLASH` (`k=16`) | **`188.7`** | **`538.9` / `615.0`** (`635.4` pk) | `499.5` | `601.0` |
| [`deployment-multiuser.yaml`](deployment-multiuser.yaml) | Plain (no drafter) | `80.5` | `79.4` / `81.0` | **`625.4`** (**+25%**) | **`1,204.7`** (**2.0×**, `77/stream`) |
| `NGRAM` baseline *(0 draft VRAM)* | `NGRAM` (`k=16`) | `83.4` | `263.7` / `279.7` | `332.0` | `646.4` |

For `C8–C16` multimodal serving, disabling DFlash-2 via [`deployment-multiuser.yaml`](deployment-multiuser.yaml) doubles `C16` throughput (`1,204.7` vs `601.0 tok/s`) with `127 ms` TTFT p50 (`29.01 GiB` idle VRAM at `--mem-fraction-static 0.86`; `memory.request: 28GiB` matches `deployment.yaml`).
