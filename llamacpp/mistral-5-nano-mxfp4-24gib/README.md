# Mistral-5-Nano (95B-A7B) Native MXFP4 on llama.cpp 1.2.0-dev, 24 GiB (`--n-cpu-moe 29`, 2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 4000 Blackwell (24 GiB GDDR7). Serves the **lossless native MXFP4** `95B-A7B` checkpoint ([`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF), `50 GiB`, 40 MoE layers) on a single 24 GiB discrete GPU with **two 65,536-token `q8_0` KV slots** (`131,072` total context) using static MoE placement (`--load-mode none --n-cpu-moe 29`), keeping all attention/trunk weights, `2×64k` KV, and 11 MoE layers on GPU in **17.9 GiB** VRAM (`18,316 MiB` post-benchmark `nvidia-smi`). Sustains **42.7–36.3 tok/s** single-stream across `0.5k–60k` prompts (**44.6 tok/s** per-stream C1, **54.7 tok/s** C2 aggregate; **4/6** contract checks pass — `thinking_on`, `tool_call`, `json_schema`, `56k` retrieval pass; `thinking_off` fails as always-on reasoning and `prefix_cache` turn-2 hit the 64-token budget inside reasoning; benchmarked under alias `mistral-5-nano-mxfp4-24gib-static`) — **15× faster at `16k`** than dynamic `--moe-cache-mib` on the same GPU (`2.75 tok/s`).

Other tiers in this Mistral-5-Nano ladder: [8 GiB (`--cpu-moe`, `1×32k`)](../mistral-5-nano-mxfp4-8gib/) (`25.6–23.6 tok/s`, `5.89 GiB`) · [12–16 GiB (`--n-cpu-moe 36`, `2×64k`)](../mistral-5-nano-mxfp4-16gib/) (`15.0–23.6 tok/s`, `9.83 GiB`) · [24 GiB (this recipe)](.).

| | |
|---|---|
| Target hardware | Single 24 GiB discrete GPU (RTX 3090 / RTX 4090 / RTX PRO 4000 Blackwell) + 52 GiB host RAM |
| Measured on | 1x NVIDIA RTX PRO 4000 Blackwell (24 GiB), AMD EPYC 7663, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 615.71.09, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) at `f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b` (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `50 GiB`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE placement | `--load-mode none --n-cpu-moe 29` (all attention/trunk + 11 MoE layers + `2×64k` KV on GPU, 29 MoE layers in host RAM) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-mistral-5-nano-mxfp4-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/mistral-5-nano-mxfp4-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/mistral-5-nano-mxfp4-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-mistral-5-nano-mxfp4-24gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment mistral-5-nano-mxfp4-24gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"mistral-5-nano-mxfp4-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 35 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **42.7 / 43.4 / 39.7 / 40.9 / 38.6 / 36.3** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **461 / 596 / 623 / 622 / 604 / 585** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 1.12 / 3.38 / 12.9 / 25.8 / 49.9 / 104 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **42.4 / 54.7** tokens/s |
| Per-stream decode median (1 / 2 streams) | **44.6 / 28.9** tokens/s |
| TTFT p50 (1 / 2 streams) | 0.626 / 1.04 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **17.9 GiB** (`18,316 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**4/6 PASS**):

| Manifest | Thinking on | Thinking off (`always_on` model) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | always-on reasoning (answered `399`, no tag leak; probe invoked with `enable_thinking`) | pass | pass | **99.74%** cached tokens; 18.25 → 0.33 s (**54.88×** speedup); note turn-2 answer exhausted 64-token budget inside reasoning | pass at 55,645 tokens (`56k` target, TTFT 95.9 s) | [JSON](bench/contract/deployment.json) |
