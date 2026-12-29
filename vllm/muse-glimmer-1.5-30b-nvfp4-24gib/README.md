# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM (24 GiB Blackwell GPU)

Text-only `24 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache 2.0) on **vLLM** (`PR #75696`) with **DFlash-2 speculative decoding** and hybrid **`nvfp4_swa_fp8` KV cache** (`NVFP4` global layers + `FP8` SWA layers via FlashInfer XQA on SM120).

By disabling the vision encoder (`language_model_only: true`), target + DFlash-2 weights load in **`16.84 GiB`**, leaving `2.5 GiB` of `nvfp4_swa_fp8` KV cache (`~93k` tokens) inside **`21.81 GiB` idle / `22.42 GiB` peak VRAM**. On SM120, vLLM executes all `104` MLP layers via native **FlashInfer CUTLASS FP4 Tensor Cores** (`FlashInferCutlassNvFp4LinearKernel`) and weight-only attention layers via `MarlinNvFp4LinearKernel`, making it the **fastest 24 GiB recipe across all metrics**: **`221–168 tok/s`** decode across `0.5k–30k` context, **`5,208–9,685 tok/s`** prefill (**`3.48 s` TTFT at 30k**), and **`551 tok/s` aggregate at `C4`** (`154 tok/s/stream`).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-muse-glimmer-1.5-30b-nvfp4-24gib`) marked `outside_keystone`: Requires a vLLM PR #75696 build and a local DFlash-2 drafter path; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-nvfp4-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (native `engine: vllm`) |
| Engine | `vLLM` `0.36.0rc1.dev392+g1bd35fc70` + PR `#75696` (`muse_glimmer.py` from `9a768a0604`), `flashinfer-python 0.7.7`, CUDA `13.0`, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (`16.21 GiB`, Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (`1.74 GiB`, Apache 2.0, downloaded manually) |
| Hardware measured | Projected 24 GiB Blackwell discrete fit (measured on 1× NVIDIA GeForce RTX 5090 32 GB; `21.81 GiB` idle / `22.42 GiB` peak VRAM) |
| Context & concurrency | `65,536` context, `max_concurrent_requests: 4`, `kv_cache_dtype: nvfp4_swa_fp8`, `memory: {kv_cache: 2560MiB}`, `language_model_only: true` |
| Measured | `2026-12-19` |

> [!NOTE]
> **24 GiB standalone reserve note:** Measured idle VRAM is `21.81 GiB` (`22,336 MiB`) and active peak during `C4` is `22.42 GiB` (`22,962 MiB`). On a physical 24 GiB GPU where Keystone's default 8% standalone reserve manages `22.08 GiB`, lower `memory.kv_cache` to `2GiB` (`~74k` tokens, keeping peak below `22.0 GiB`) or adjust `free_reserve`.
>
> **Why `language_model_only: true`:** With multimodal enabled, vLLM reserves a `76,800`-token video encoder cache during profiling, which OOMs both 24 GiB and 32 GiB GPUs during warmup. Use [`custom/muse-glimmer-1.5-30b-llamacpp-24gib`](../../custom/muse-glimmer-1.5-30b-llamacpp-24gib/) if you need vision inside 24 GiB.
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
  --file vllm/muse-glimmer-1.5-30b-nvfp4-24gib/deployment.yaml --activate --wait

# 4. Verify inference through Keystone
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)" \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-15-30b-vllm-24gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"reasoning_effort":"low","temperature":0}'
```

## Measured Performance & Serving Contract

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C4`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **221** | 5,208 | 0.094 | 22.4 |
| `2k` | **209** | 8,699 | 0.233 | 22.4 |
| `8k` | **182** | 9,685 | 0.835 | 22.4 |
| `16k` | **179** | 9,375 | 1.71 | 22.4 |
| `30k` | **168** | 8,660 | 3.48 | 22.4 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|
| `C1` | **199** *(peak 350)* | 205 | 0.071 | 22.4 |
| `C2` | **351** *(peak 363)* | 187 | 0.106 | 22.4 |
| `C4` | **551** *(peak 553)* | 154 | 0.156 | 22.4 |

- **Startup:** `136 s` cached start to ready (`22,336 MiB` / `21.81 GiB` idle VRAM, `22.42 GiB` peak VRAM).
- **Serving contract (`5/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`, `0.28 s`), `thinking_off` via `reasoning_effort: low` (`399`, `0.17 s`), `tool_call` (`get_weather`, `0.31 s`), `json_schema` (`1.71 s`), and `28k` needle retrieval (**PASS**, `3.18 s` TTFT) all pass. `prefix_cache` achieved a **`2.95×` TTFT speedup** (`0.287 s → 0.097 s → 0.094 s`), confirming active prefix caching, but flagged `pass: false` because turn 2 omitted the expected needle token under the compact `2.5 GiB` `nvfp4_swa_fp8` pool (the 32 GiB `8.26 GiB` pool passes all `6/6`).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the 24 GiB head-to-head against `llama.cpp` and SGLang.
