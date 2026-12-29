# Nemotron-Labs Cascade-3 30B-A3B FP8 on stock vLLM 0.35.0 (48 GiB tier, 262k, C8)

**Best 48 GiB Ada/Hopper/Blackwell recipe:** `39.62 GiB` peak VRAM (`8.4 GiB` headroom on 48 GiB cards), flat **`209–195 tok/s`** across `0.5k–110k`, **`738 tok/s` C8**, and highest GSM8K score in the suite (**`236/250`, `94.4%`**).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-nemotron-cascade-3-30b-a3b-fp8-48gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/nemotron-cascade-3-30b-a3b-fp8-48gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/nemotron-cascade-3-30b-a3b-fp8-48gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-nemotron-cascade-3-30b-a3b-fp8-48gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, `flashinfer-python 0.7.6.post1`), zero `trust_remote_code` |
| Checkpoint | [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-FP8`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-FP8) @ `0677e1c14b9d008ced5c2a0acdbd7610e3c1c4f6` (`31.05 GiB` ModelOpt 0.49.0 `MAMBA_MOE_FP8_CONSERVATIVE_CFG`, lossless BF16 Mamba/Attention/gates, OpenMDW-1.1, rebuilt by [convert/quantize_cascade3.py](convert/quantize_cascade3.py)) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **48 GiB** (`39.12 GiB` idle / **`39.62 GiB`** sampled peak) |
| Context & concurrency | `262,144` context, `max_concurrent_requests: 8`, `4GiB` BF16 KV (`auto`), `reasoning_parser: nemotron_v3`, `tool_call_parser: qwen3_coder` |
| Startup | `140 s` |
| Accuracy gate | GSM8K-250 `236/250` (`94.4%`, 3 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
| Measured | `2026-12-20` |

## Quickstart

```bash
# 1. Register the engine
keystone engine add ~/vllm-0.35.0-venv --name vllm --deep-park disabled \
  --approve-option=--enable-prefix-caching \
  --approve-option=--enable-prompt-tokens-details \
  --approve-option=--disable-flashinfer-autotune \
  --env VLLM_USE_DEEP_GEMM=0 --env VLLM_ENGINE_READY_TIMEOUT_S=900

# 2. Deploy and start
keystone deploy model --file vllm/nemotron-cascade-3-30b-a3b-fp8-48gib/deployment.yaml
keystone start deployment cascade3-vllm-fp8-48gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-vllm-fp8-48gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **209** | 12,656 | 0.040 | 39.12 |
| `2k` | **209** | 31,487 | 0.065 | 39.12 |
| `8k` | **209** | 39,132 | 0.204 | 39.61 |
| `16k` | **210** | 37,868 | 0.421 | 39.61 |
| `30k` | **208** | 35,556 | 0.848 | 39.61 |
| `60k` | **201** | 30,602 | 1.98 | 39.61 |
| `110k` | **195** | 24,695 | 4.49 | 39.61 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **212** | 215 | 0.042 | 0.043 | 39.61 |
| `C2` | **341** | 175 | 0.078 | 0.080 | 39.61 |
| `C4` | **516** | 131 | 0.082 | 0.084 | 39.62 |
| `C8` | **738** | 93.6 | 0.085 | 0.087 | 39.62 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `218` chars reasoning) | pass (`0` reasoning tok, `429`) | pass (`get_weather`) | pass | pass (**97.32%** cached, **6.24×** TTFT speedup) | pass at **116,573** tokens (`4.812 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
