# Nemotron-Labs Cascade-3 30B-A3B FiskQ-MXFP4 on llama.cpp (16 GiB tier, 1×32k)

Fits inside **16 GiB** discrete GPUs with ~1.7 GiB headroom (`14.31 GiB` sampled peak), keeping 19 of 23 MoE layers on GPU.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-nemotron-cascade-3-30b-a3b-mxfp4-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-nemotron-cascade-3-30b-a3b-mxfp4-16gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | llama.cpp `1.2.0-dev` (`3b72f5d`, `-DGGML_CUDA=ON`, SM120) |
| Checkpoint | [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) @ `d08ccfad63207e0d19780e9dbce4535efb816114` (`Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4.gguf`, `15.94 GiB`, OpenMDW-1.1) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **16 GiB** (`14.25 GiB` / `14,589 MiB` idle, **`14.31 GiB`** sampled peak) |
| Context & concurrency | `32,768` (`1×32k`, `q8_0` KV, `--n-cpu-moe 9` keeping 19 of 23 MoE blocks on GPU) |
| Startup | `3.1 s` |
| Accuracy gate | GSM8K-250 `235/250` (`94.0%`, 6 trunc, 0 err), Tools-30 `29/30` (`96.7%`, 0 leaks) |
| Measured | `2026-12-20` |

## Quickstart

```bash
# 1. Register the engine
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp

# 2. Deploy and start
keystone deploy model --file llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib/deployment.yaml
keystone start deployment cascade3-llamacpp-16gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-llamacpp-16gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **282** | 3,206 | 0.152 | 14.31 |
| `2k` | **277** | 4,064 | 0.496 | 14.31 |
| `8k` | **270** | 4,361 | 1.84 | 14.31 |
| `16k` | **265** | 4,532 | 3.52 | 14.31 |
| `30k` | **238** | 4,574 | 6.59 | 14.31 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **258** | 275 | 0.123 | 0.138 | 14.31 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `133` chars reasoning) | pass (`0` reasoning tok, `429`) | pass (`get_weather`) | pass | pass (**99.76%** cached, **20.84×** TTFT speedup) | pass at **29,694** tokens (`5.965 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
