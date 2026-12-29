# MiniMax-M3.1-Flash Maya-XS + DSpark on llama.cpp 1.2.0-dev, 80 GiB MoE-cache (2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e). Brings **428B-parameter MiniMax-M3.1-Flash** ([`peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF), `Maya-XS` `IQ1_S`, `86.60 GiB`) plus the `1.95 GiB` **DSpark `k=7`** speculative drafter ([`unsloth/MiniMax-M3.1-Flash-GGUF`](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF)) to a **single 80 GiB discrete GPU** with **two 65,536-token `q8_0` KV slots** (`131,072` total context) using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 58000 --moe-cache-cpu-share 0`). Peaks at **79.1 GiB** VRAM (`80,991 MiB` post-benchmark `nvidia-smi` of `81,920 MiB` — uses the full 80 GiB card and exceeds an 8% managed reserve of `73.6 GiB`; lower `--moe-cache-mib` to `51500`–`54000` for tighter reserve headroom or target a 96 GiB card), delivering **34.9–27.0 tok/s** across **`0.5k–60k`** (**37.8 tok/s** at `2k`, **32.6 tok/s** per-stream C1, **32.1 tok/s** C2 aggregate, DSpark **$\tau = 2.87$** — **~2× faster** and **2× longer context** than [1× GB10](../minimax-m3.1-flash-maya-xs-gb10/)) while passing **6/6 serving contract checks** (`99.70%` prefix cache, `18.44×` TTFT speedup, `49.6k` retrieval PASS).

| | |
|---|---|
| Target hardware | Single 80 GiB+ discrete GPU (A100-80GB / H100-80GB / RTX PRO 6000 96GB) + 96 GiB host RAM |
| Measured on | 1x NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e), AMD EPYC 7742, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 595.112.13, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF) at `0ac574071c3322f02b540f3547f9ef1bc48eb494` (`Maya-XS`, 2 shards, `86.60 GiB`) |
| Drafter | [`unsloth/MiniMax-M3.1-Flash-GGUF`](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) at `b17b7f5459c0b8f127ea12ee774409b282521d6a` (`dspark-MiniMax-M3.1-Flash-Q8_0.gguf`, `1.95 GiB`, `--spec-type draft-dspark --spec-draft-n-max 7`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 58000 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-minimax-m3.1-flash-maya-xs-80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/minimax-m3.1-flash-maya-xs-80gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/minimax-m3.1-flash-maya-xs-80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-minimax-m3.1-flash-maya-xs-80gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment minimax-m31-flash-maya-xs-80gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"minimax-m31-flash-maya-xs-80gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **34.9 / 37.8 / 33.9 / 33.1 / 31.4 / 27.0** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **280 / 290 / 277 / 266 / 242 / 205** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 1.74 / 7.02 / 29.0 / 60.3 / 124 / 294 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **30.5 / 32.1** tokens/s |
| Per-stream decode median (1 / 2 streams) | **32.6 / 17.4** tokens/s |
| DSpark draft acceptance / $\tau$ (1 / 2 streams) | **26.9% ($\tau=2.87$) / 25.5% ($\tau=2.76$)** |
| TTFT p50 (1 / 2 streams) | 1.14 / 1.68 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **79.1 GiB** (`80,991 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 contract checks PASS**, **1/4** optional replay probes):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.70%** cached tokens; 32.56 → 1.77 s, **18.44×** speedup) | pass at 49,636 tokens (`56k` target, TTFT 259.2 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Serves the identical pinned `Maya-XS` checkpoint (`peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF` @ `0ac574071c3322f02b540f3547f9ef1bc48eb494`) qualified in [llamacpp/minimax-m3.1-flash-maya-xs-gb10](../minimax-m3.1-flash-maya-xs-gb10/): **GSM8K 243/250 (97.2%)**, **Tools 30/30 (100.0%)**, and **HumanEval 152/164 (92.7%)**.
