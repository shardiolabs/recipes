# Nemotron-Labs Cascade-3 30B-A3B BF16 on stock vLLM 0.35.0 (80+ GiB tier, 262k, C8)

**Official unquantized BF16 reference recipe** for 80 GiB / 96 GiB / 128 GiB GPUs (`70.19 GiB` peak VRAM, `1,264,796` BF16 KV tokens). Runs stock `vLLM 0.35.0` with **zero `trust_remote_code`** — vLLM natively provides `NemotronHForCausalLM`, `nemotron_v3` reasoning parser, `qwen3_coder` tool parser, and auto-enables `mamba_ssm_cache_dtype=float32`.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-nemotron-cascade-3-30b-a3b-bf16-80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/nemotron-cascade-3-30b-a3b-bf16-80gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/nemotron-cascade-3-30b-a3b-bf16-80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-nemotron-cascade-3-30b-a3b-bf16-80gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, `flashinfer-python 0.7.6.post1`), zero `trust_remote_code` |
| Checkpoint | [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) @ `69f8b672dd1512d2c3025183798d2276ef400c52` (`58.84 GiB` official BF16, OpenMDW-1.1) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **80+ GiB** (`68.56 GiB` / `70,201 MiB` idle, **`70.19 GiB`** sampled peak) |
| Context & concurrency | `262,144` context (`1,264,796` BF16 KV tokens = `4.82×` at `262k`), `max_concurrent_requests: 8`, `8GiB` BF16 KV (`auto`), `reasoning_parser: nemotron_v3`, `tool_call_parser: qwen3_coder` |
| Startup | `9m48s (first cold JIT)` |
| Accuracy gate | GSM8K-250 `230/250` (`92.0%`, 7 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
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
keystone deploy model --file vllm/nemotron-cascade-3-30b-a3b-bf16-80gib/deployment.yaml
keystone start deployment cascade3-vllm-bf16-80gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-vllm-bf16-80gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **172** | 9,218 | 0.054 | 69.77 |
| `2k` | **172** | 23,395 | 0.087 | 69.77 |
| `8k` | **173** | 31,235 | 0.256 | 70.19 |
| `16k` | **171** | 30,048 | 0.532 | 70.19 |
| `30k` | **171** | 28,819 | 1.05 | 70.19 |
| `60k` | **166** | 25,397 | 2.38 | 70.19 |
| `110k` | **161** | 21,215 | 5.22 | 70.19 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **173** | 175 | 0.039 | 0.040 | 70.19 |
| `C2` | **260** | 132 | 0.069 | 0.073 | 70.19 |
| `C4` | **363** | 91.8 | 0.082 | 0.083 | 70.19 |
| `C8` | **481** | 60.7 | 0.096 | 0.097 | 70.19 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `211` chars reasoning) | pass (`0` reasoning tok, `399`) | pass (`get_weather`) | pass | pass (**97.32%** cached, **6.88×** TTFT speedup) | pass at **116,573** tokens (`5.56 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
