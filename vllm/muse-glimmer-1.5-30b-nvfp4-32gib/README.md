# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM (32 GiB Blackwell GPU)

Highest-throughput `32 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache 2.0) on **vLLM** (`PR #75696`) with **DFlash-2 speculative decoding** and hybrid **`nvfp4_swa_fp8` KV cache** (`NVFP4` global layers + `FP8` SWA layers via FlashInfer XQA on SM120).

On a single NVIDIA RTX 5090 `32 GB`, weights load in `16.84 GiB` (`language_model_only: true`), and Keystone grants `8.26 GiB` of `nvfp4_swa_fp8` KV cache holding **`307,054` tokens (`2.34×` concurrency at `131k` context)** inside **`27.80 GiB` idle / `28.30 GiB` peak VRAM**. Running all `104` MLP layers on native **SM120 FP4 Tensor Cores** (`FlashInferCutlassNvFp4LinearKernel`) yields **`222–157 tok/s`** flat decode all the way to **`60k` context**, **`5,062–9,550 tok/s`** prefill (`3.48 s` TTFT at 30k, `8.20 s` at 60k), **`790 tok/s` median (`817 tok/s` peak) aggregate throughput at `C8`** (`122 tok/s/stream`), and **`6/6` serving contract PASS**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-muse-glimmer-1.5-30b-nvfp4-32gib`) marked `outside_keystone`: Requires a vLLM PR #75696 build (and optional local DFlash-2 drafter); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-nvfp4-32gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (native `engine: vllm`) |
| Engine | `vLLM` `0.36.0rc1.dev392+g1bd35fc70` + PR `#75696` (`muse_glimmer.py` from `9a768a0604`), `flashinfer-python 0.7.7`, CUDA `13.0`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (`16.21 GiB`, Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (`1.74 GiB`, Apache 2.0, downloaded manually) |
| Hardware measured | 1× NVIDIA GeForce RTX 5090 `32 GB` (`27.80 GiB` idle / `28.30 GiB` peak VRAM) |
| Context & concurrency | `131,072` context (`307,054` GPU KV tokens = `2.34×` at 131k), `max_concurrent_requests: 8`, `kv_cache_dtype: nvfp4_swa_fp8`, `memory: {request: 28GiB}`, `language_model_only: true` |
| Measured | `2026-12-19` |

> [!NOTE]
> **Why `language_model_only: true`:** With multimodal enabled, vLLM allocates a `76,800`-token video encoder cache during profiling and OOMs `31.84 GiB` during warmup. If you need vision in 32 GiB, use [`sglang/muse-glimmer-1.5-30b-nvfp4-32gib`](../../sglang/muse-glimmer-1.5-30b-nvfp4-32gib/) or [`custom/muse-glimmer-1.5-30b-llamacpp-32gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-32gib/).
>
> **Tool-calling parser (`muse` vs `muse_glimmer`):** [deployment.yaml](deployment.yaml) selects vLLM's unified state-machine parser (`reasoning_parser: muse`, `tool_call_parser: muse`, built into `1bd35fc70` via `vllm/parser/muse.py`) rather than the legacy `muse_glimmer` compatibility wrapper used during the `2026-12-19` benchmark capture. On `1bd35fc70`, `muse_glimmer` drops `to=commentary` updates, coerces `"type": "string"` arguments containing valid JSON/numbers/booleans into non-strings (`_preserve_string_parameters = False`), can drop the first of two streamed parallel calls inside a multi-token DFlash-2 delta, and reports `reasoning_tokens: 0`. The unified `muse` parser preserves string parameter types via `ParameterTypesCache`, routes `to=commentary` to `content`, normalizes doubled bare tool names (`read.read` → `read`), matches framing by special-token IDs, and counts `reasoning_tokens`. Verify multi-turn/streaming tool calling after deployment with `tools/chat-contract/verify_chat_contract.py --tool-probes`, and serve coding agents with Meta's recommended sampling (`temperature: 1.0`, `top_p: 0.95`, `top_k: 64`, `repetition_penalty: 1.0`).

## Quickstart

```bash
# 1. Download the pinned DFlash-2 assistant drafter
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 2. Register the PR #75696 vLLM virtual environment
keystone engine add /path/to/vllm-muse --name vllm --deep-park disabled \
  --approve-option=--speculative-config --approve-path /home/me/drafters \
  --env MAX_JOBS=8 --env FLASHINFER_NVCC_THREADS=1 \
  --env VLLM_ENGINE_READY_TIMEOUT_S=900 --env VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0

# 3. Update the drafter path in deployment.yaml, then deploy
keystone deploy model \
  --file vllm/muse-glimmer-1.5-30b-nvfp4-32gib/deployment.yaml --activate --wait

# 4. Verify inference through Keystone
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)" \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-15-30b-vllm-32gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"reasoning_effort":"low","temperature":0}'
```

## Measured Performance & Serving Contract

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **222** | 5,062 | 0.097 | 28.3 |
| `2k` | **204** | 8,635 | 0.234 | 28.3 |
| `8k` | **174** | 9,550 | 0.836 | 28.3 |
| `16k` | **158** | 9,297 | 1.72 | 28.3 |
| `30k` | **151** | 8,664 | 3.48 | 28.3 |
| `60k` | **157** | 7,399 | 8.20 | 28.3 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **200** *(peak 353)* | 205 | 0.072 | 0.072 | 28.3 |
| `C2` | **371** *(peak 394)* | 207 | 0.100 | 0.108 | 28.3 |
| `C4` | **537** *(peak 554)* | 164 | 0.152 | 0.156 | 28.3 |
| `C8` | **790** *(peak 817)* | 122 | 0.238 | 0.239 | 28.3 |

- **Startup:** `120 s` cached start to ready (`28,464 MiB` / `27.80 GiB` idle VRAM, `28.30 GiB` peak VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`3.38×`** TTFT speedup), and `28k` needle retrieval (**PASS**, `3.19 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the full 32 GiB head-to-head against `llama.cpp` and SGLang.

## Companions: High-Concurrency Multi-User (`C16–C32`) & Zero-Drafter Suffix Decoding

Measured on 1× NVIDIA GeForce RTX 5090 `32 GB` with `vLLM 0.36.0rc1.dev627+gcc0e064c8` (`65,536` context, `max_num_seqs=32`, `nvfp4_swa_fp8` KV, unified `muse` parser, `2026-12-22` — newer build and different context/batch cap than the `2026-12-19` `deployment.yaml` C8/131k baseline above). Raw artifacts live in [`bench/companion-*.json`](bench/):

| Config (`0.36.0rc1.dev627`, `64k`, `C32`) | Speculator | Workloads `C1` | Code Edits `C1` (2 prompts, agg / decode) | `C8` agg | `C16` agg | `C32` agg |
|---|---|---:|---:|---:|---:|---:|
| `DFlash-2` *(same build @ `C32`/`64k`)* | `dflash` (`k=15`) | **`244.9`** | **`618.0` / `674.5`** (`682.8` pk) | **`984.3`** *(1,185 pk)* | `1,132.9` | `1,350.7` |
| [`deployment-multiuser.yaml`](deployment-multiuser.yaml) | Plain (no drafter) | `83.5` | — *(not run)* | `679.4` | **`1,345.5`** | **`2,567.3`** (`82/stream`) |
| [`deployment-suffix.yaml`](deployment-suffix.yaml) | `suffix` (`k=16`, 0 draft VRAM) | `93.8` | `302.8` / `311.9` (`333.2` pk) | `500.6` | `900.9` | — |
| `ngram` baseline *(0 draft VRAM)* | `ngram` (`k=16`) | `81.2` | `222.5` / `229.5` | `397.0` | `519.5` | — |

- Use [`deployment.yaml`](deployment.yaml) (`DFlash-2`) for **`C1–C8` interactive and coding workloads** (`244.9` C1, `674.5` code-edit decode, `984–1,185` C8 on `0.36.0rc1.dev627`).
- Use [`deployment-multiuser.yaml`](deployment-multiuser.yaml) for **`C16–C32` multi-user serving** (`2,567.3 tok/s` at `C32`, **+90% faster** than DFlash-2 while keeping `82 tok/s/stream` and `134 ms` TTFT; note `12.06 GiB` KV holds `1.67M` tokens = `25.55×` at `65,536`, so 32 simultaneous full-65k prompts will queue).
- Use [`deployment-suffix.yaml`](deployment-suffix.yaml) (requires `--approve-option=--speculative-config`) when you want **zero draft-model VRAM** (`12.06 GiB` KV cache) with **`302.8` agg / `311.9` decode tok/s** on code edits (**+36%** aggregate over `ngram`'s `222.5`).
