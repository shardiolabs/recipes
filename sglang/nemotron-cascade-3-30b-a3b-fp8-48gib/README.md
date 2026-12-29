# Nemotron-Labs Cascade-3 30B-A3B FP8 on stock SGLang 1.0.1 (48 GiB tier, 262k, C8)

Beats vLLM FP8 on short-context (`231` vs `209` tok/s at `0.5k`) and C8 aggregate (**`796`** vs `738` tok/s) with **`10.0×`** Unified Radix Cache speedup inside **`41.43 GiB` peak VRAM**. Requires `--attention-backend triton` on SM120.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-nemotron-cascade-3-30b-a3b-fp8-48gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/nemotron-cascade-3-30b-a3b-fp8-48gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/nemotron-cascade-3-30b-a3b-fp8-48gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-nemotron-cascade-3-30b-a3b-fp8-48gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, `flashinfer-python 0.7.7`), zero `trust_remote_code` |
| Checkpoint | [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-FP8`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-FP8) @ `0677e1c14b9d008ced5c2a0acdbd7610e3c1c4f6` (`31.05 GiB` ModelOpt FP8, OpenMDW-1.1) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **48 GiB** (`40.80 GiB` / `41,783 MiB` idle, **`41.43 GiB`** sampled peak) |
| Context & concurrency | `262,144` context, `max_concurrent_requests: 8`, `4GiB` BF16 KV, `--mamba-ssm-dtype float32`, `--max-mamba-cache-size 40`, `--attention-backend triton`, `reasoning_parser: nemotron_3`, `tool_call_parser: qwen3_coder` |
| Startup | `101 s` |
| Accuracy gate | GSM8K-250 `236/250` (`94.4%`, 3 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
| Measured | `2026-12-20` |

## Quickstart

```bash
# 1. Register the engine
keystone engine add ~/sglang-1.0.1-venv --name sglang --deep-park disabled \
  --approve-option=--mamba-ssm-dtype \
  --approve-option=--cuda-graph-max-bs-decode \
  --approve-option=--max-mamba-cache-size \
  --approve-option=--attention-backend

# 2. Deploy and start
keystone deploy model --file sglang/nemotron-cascade-3-30b-a3b-fp8-48gib/deployment.yaml
keystone start deployment cascade3-sglang-fp8-48gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-sglang-fp8-48gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **231** | 13,619 | 0.036 | 41.41 |
| `2k` | **225** | 33,091 | 0.061 | 41.41 |
| `8k` | **207** | 45,656 | 0.175 | 41.41 |
| `16k` | **189** | 40,526 | 0.394 | 41.41 |
| `30k` | **161** | 33,384 | 0.903 | 41.41 |
| `60k` | **123** | 23,404 | 2.59 | 41.41 |
| `110k` | **88.9** | 15,689 | 7.06 | 41.41 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **231** | 233 | 0.027 | 0.029 | 41.41 |
| `C2` | **346** | 175 | 0.043 | 0.046 | 41.41 |
| `C4` | **527** | 133 | 0.053 | 0.054 | 41.41 |
| `C8` | **796** | 100 | 0.059 | 0.060 | 41.43 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `218` chars reasoning) | pass (`0` reasoning tok, `399`) | pass (`get_weather`) | pass | pass (**98.79%** cached, **10.0×** TTFT speedup) | pass at **116,573** tokens (`7.739 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
