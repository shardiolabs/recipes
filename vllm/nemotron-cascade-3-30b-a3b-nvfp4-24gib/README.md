# Nemotron-Labs Cascade-3 30B-A3B NVFP4 on stock vLLM 0.35.0 (24 GiB tier, 65k)

Measured `22.24 GiB` idle VRAM (`24.15 GiB` sampled peak at `60k` prompt on a 96 GiB card due to activation buffer growth at 60k; on strict `24.0 GiB` discrete cards reduce `kv_cache` to `512MiB` or `context_length` to `32768`, or use `tensorfold` at `20.21 GiB` peak / `llamacpp` at `23.10 GiB` peak).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/nemotron-cascade-3-30b-a3b-nvfp4-24gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/nemotron-cascade-3-30b-a3b-nvfp4-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-nemotron-cascade-3-30b-a3b-nvfp4-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, `flashinfer-python 0.7.6.post1`), zero `trust_remote_code` |
| Checkpoint | [`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`](https://huggingface.co/shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4) @ `5d13b5a0b2e3589451d0ed1b43cbe4728191b1f6` (`18.90 GiB` ModelOpt 0.49.0 `MAMBA_MOE_NVFP4_CONSERVATIVE_CFG`, lossless BF16 Mamba/Attention/gates, OpenMDW-1.1, rebuilt by [convert/quantize_cascade3.py](convert/quantize_cascade3.py); `5d13b5a0` differs from measured `5c79b82e` only in `generation_config.json` default sampling `temperature=1.0, top_p=0.95, top_k=-1`, and benchmarks used explicit `temperature=0`) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **24 GiB** (`22.24 GiB` / `22,775 MiB` idle, **`24.15 GiB`** sampled peak) |
| Context & concurrency | `65,536` context, `max_concurrent_requests: 4`, `1GiB` BF16 KV (`auto`), `reasoning_parser: nemotron_v3`, `tool_call_parser: qwen3_coder` |
| Startup | `98 s` |
| Accuracy gate | GSM8K-250 `231/250` (`92.4%`, 7 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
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
keystone deploy model --file vllm/nemotron-cascade-3-30b-a3b-nvfp4-24gib/deployment.yaml
keystone start deployment cascade3-vllm-nvfp4-24gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-vllm-nvfp4-24gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **228** | 12,892 | 0.039 | 23.64 |
| `2k` | **228** | 40,711 | 0.050 | 23.64 |
| `8k` | **227** | 53,516 | 0.149 | 24.15 |
| `16k` | **227** | 50,768 | 0.315 | 24.15 |
| `30k` | **228** | 46,704 | 0.646 | 24.15 |
| `60k` | **224** | 38,444 | 1.58 | 24.15 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **229** | 233 | 0.041 | 0.041 | 24.15 |
| `C2` | **381** | 196 | 0.076 | 0.077 | 24.15 |
| `C4` | **637** | 163 | 0.078 | 0.079 | 24.15 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `208` chars reasoning) | pass (`0` reasoning tok, `399`) | pass (`get_weather`) | pass | pass (**97.32%** cached, **4.7×** TTFT speedup) | pass at **59,357** tokens (`1.56 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
