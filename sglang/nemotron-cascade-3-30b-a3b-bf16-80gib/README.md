# Nemotron-Labs Cascade-3 30B-A3B BF16 on stock SGLang 1.0.1 (80+ GiB tier, 262k, C8)

Official unquantized BF16 on stock `SGLang 1.0.1` (`69.94 GiB` peak VRAM, `1,082,872` BF16 KV tokens, Unified Radix Cache FULL+MAMBA). Requires `--attention-backend triton` on SM120 to avoid default FlashInfer/FA3 GQA-16:1 logit corruption (`1/6` garbled without it -> **`6/6` PASS** with it).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-nemotron-cascade-3-30b-a3b-bf16-80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/nemotron-cascade-3-30b-a3b-bf16-80gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/nemotron-cascade-3-30b-a3b-bf16-80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-nemotron-cascade-3-30b-a3b-bf16-80gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, `flashinfer-python 0.7.7`), zero `trust_remote_code` |
| Checkpoint | [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) @ `69f8b672dd1512d2c3025183798d2276ef400c52` (`58.84 GiB` official BF16, OpenMDW-1.1) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **80+ GiB** (`69.32 GiB` / `70,985 MiB` idle, **`69.94 GiB`** sampled peak) |
| Context & concurrency | `262,144` context (`1,082,872` BF16 KV tokens), `max_concurrent_requests: 8`, `8GiB` BF16 KV, `--mamba-ssm-dtype float32`, `--max-mamba-cache-size 40`, `--attention-backend triton`, `reasoning_parser: nemotron_3`, `tool_call_parser: qwen3_coder` |
| Startup | `51 s (warm) / 9m53s (first JIT)` |
| Accuracy gate | GSM8K-250 `230/250` (`92.0%`, 7 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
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
keystone deploy model --file sglang/nemotron-cascade-3-30b-a3b-bf16-80gib/deployment.yaml
keystone start deployment cascade3-sglang-bf16-80gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-sglang-bf16-80gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **179** | 9,331 | 0.054 | 69.91 |
| `2k` | **175** | 24,620 | 0.081 | 69.91 |
| `8k` | **165** | 37,357 | 0.214 | 69.91 |
| `16k` | **153** | 33,984 | 0.470 | 69.91 |
| `30k` | **134** | 28,689 | 1.05 | 69.91 |
| `60k` | **107** | 21,048 | 2.88 | 69.91 |
| `110k` | **79.8** | 14,615 | 7.58 | 69.92 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **178** | 181 | 0.040 | 0.040 | 69.92 |
| `C2` | **256** | 130 | 0.057 | 0.074 | 69.92 |
| `C4` | **360** | 90.9 | 0.083 | 0.084 | 69.92 |
| `C8` | **489** | 61.7 | 0.090 | 0.091 | 69.94 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `226` chars reasoning) | pass (`0` reasoning tok, `399`) | pass (`get_weather`) | pass | pass (**98.79%** cached, **8.58×** TTFT speedup) | pass at **116,573** tokens (`8.228 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
