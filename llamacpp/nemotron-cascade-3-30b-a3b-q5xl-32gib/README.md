# Nemotron-Labs Cascade-3 30B-A3B FiskQ-Q5_0_XL on llama.cpp (32 GiB tier, 4×32k)

Highest-fidelity FiskQ GGUF (`0.0199` 4-domain KL) fitting comfortably inside **32 GiB** GPUs (`25.50 GiB` sampled peak, `6.5 GiB` headroom) with `3.8 s` startup.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-nemotron-cascade-3-30b-a3b-q5xl-32gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-nemotron-cascade-3-30b-a3b-q5xl-32gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | llama.cpp `1.2.0-dev` (`3b72f5d`, `-DGGML_CUDA=ON`, SM120) |
| Checkpoint | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) @ `d08ccfad63207e0d19780e9dbce4535efb816114` (`Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-Q5_0_XL.gguf`, `22.73 GiB`, OpenMDW-1.1) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **32 GiB** (`25.44 GiB` / `26,051 MiB` idle, **`25.50 GiB`** sampled peak) |
| Context & concurrency | `131,072` total (`4×32k`, `q8_0` KV, 100% GPU resident) |
| Startup | `3.8 s` |
| Accuracy gate | GSM8K-250 `234/250` (`93.6%`, 5 trunc, 0 err), Tools-30 `28/30` (`93.3%`, 0 leaks) |
| Measured | `2026-12-20` |

## Quickstart

```bash
# 1. Register the engine
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp

# 2. Deploy and start
keystone deploy model --file llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib/deployment.yaml
keystone start deployment cascade3-llamacpp-32gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-llamacpp-32gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **294** | 7,254 | 0.070 | 25.50 |
| `2k` | **292** | 10,628 | 0.189 | 25.50 |
| `8k` | **283** | 12,848 | 0.625 | 25.50 |
| `16k` | **277** | 13,198 | 1.21 | 25.50 |
| `30k` | **261** | 13,151 | 2.30 | 25.50 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **293** | 300 | 0.046 | 0.046 | 25.50 |
| `C2` | **438** | 226 | 0.077 | 0.082 | 25.50 |
| `C4` | **586** | 154 | 0.169 | 0.176 | 25.50 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `113` chars reasoning) | pass (`0` reasoning tok, `429`) | pass (`get_weather`) | pass | pass (**99.76%** cached, **13.14×** TTFT speedup) | pass at **29,694** tokens (`2.362 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
