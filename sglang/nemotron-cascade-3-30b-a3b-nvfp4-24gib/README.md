# Nemotron-Labs Cascade-3 30B-A3B NVFP4 on stock SGLang 1.0.1 (24 GiB tier, 65k)

Strictly fits `<24.0 GiB` (`23.76 GiB` sampled peak) by disabling SGLang's `1.32 GiB` breakable prefill CUDA graph (`cuda_graphs: {prefill: false, decode: true}`) and using `--mamba-ssm-dtype float16`, achieving **`269 tok/s`** single-stream decode (`0.5k`). Note: with `max_mamba_cache_size: 8` under RadixAttention, concurrent requests serialize (`267 tok/s` across C1–C4); for multi-stream 24 GiB use `tensorfold` (`848 tok/s` C4) or `llamacpp` (`618 tok/s` C4). Requires `--attention-backend triton` on SM120 to avoid default FlashInfer/FA3 GQA-16:1 logit corruption.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/nemotron-cascade-3-30b-a3b-nvfp4-24gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/nemotron-cascade-3-30b-a3b-nvfp4-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-nemotron-cascade-3-30b-a3b-nvfp4-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, `flashinfer-python 0.7.7`), zero `trust_remote_code` |
| Checkpoint | [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4) @ `5d13b5a0b2e3589451d0ed1b43cbe4728191b1f6` (`18.90 GiB` ModelOpt NVFP4, OpenMDW-1.1; `5d13b5a0` differs from measured `5c79b82e` only in `generation_config.json` default sampling `temperature=1.0, top_p=0.95, top_k=-1`, and benchmarks used explicit `temperature=0`) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **24 GiB** (`22.55 GiB` / `23,091 MiB` idle, **`23.76 GiB`** sampled peak) |
| Context & concurrency | `65,536` context, `cuda_graphs: {prefill: false, decode: true}`, `--mamba-ssm-dtype float16`, `--max-mamba-cache-size 8`, `--attention-backend triton`, `reasoning_parser: nemotron_3`, `tool_call_parser: qwen3_coder` |
| Startup | `37 s` |
| Accuracy gate | GSM8K-250 `231/250` (`92.4%`, 7 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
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
keystone deploy model --file sglang/nemotron-cascade-3-30b-a3b-nvfp4-24gib/deployment.yaml
keystone start deployment cascade3-sglang-nvfp4-24gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-sglang-nvfp4-24gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **269** | 10,165 | 0.048 | 23.75 |
| `2k` | **262** | 39,216 | 0.052 | 23.76 |
| `8k` | **238** | 53,846 | 0.149 | 23.76 |
| `16k` | **212** | 47,174 | 0.339 | 23.76 |
| `30k` | **177** | 37,292 | 0.810 | 23.76 |
| `60k` | **132** | 25,303 | 2.39 | 23.76 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **267** | 272 | 0.045 | 0.046 | 23.76 |
| `C2` | **266** | 273 | 1.01 | 1.97 | 23.76 |
| `C4` | **267** | 272 | 2.93 | 5.80 | 23.76 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `242` chars reasoning) | pass (`0` reasoning tok, `399`) | pass (`get_weather`) | pass | pass (**98.79%** cached, **6.49×** TTFT speedup) | pass at **59,357** tokens (`2.37 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
