# Mistral-5-Nano (95B-A7B) Native MXFP4 on llama.cpp 1.2.0-dev, 8 GiB (`--cpu-moe`, 1×32k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 3070 (8 GiB GDDR6). Serves the **lossless native MXFP4** `95B-A7B` checkpoint ([`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF), `50 GiB`, 40 MoE layers) on an **8 GiB consumer GPU** in only **5.89 GiB** VRAM (`6,029 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 7GiB` clears Keystone 0.6.0's 8% standalone reserve of `7.36 GiB`). Keeping attention/trunk and `32k` `q8_0` KV on GPU while executing MoE layers from host RAM (`--load-mode none --cpu-moe`) eliminates PCIe MoE-cache thrashing and sustains **25.6–23.6 tok/s** across `0.5k–30k` prompts (**25.4 tok/s** per-stream C1; **4/6** serving contract checks pass — `thinking_on`, `tool_call`, `json_schema`, and `28k` retrieval pass; `thinking_off` fails as always-on reasoning and `prefix_cache` turn-2 hit the 64-token budget inside reasoning).

For `2×64k` concurrency on 12–16 GiB GPUs, see [llamacpp/mistral-5-nano-mxfp4-16gib](../mistral-5-nano-mxfp4-16gib/) (`9.83 GiB` VRAM, `29.3 tok/s` C2 aggregate).

| | |
|---|---|
| Target hardware | Single 8 GiB consumer GPU (RTX 3070 / RTX 4060 / RTX 5060) + 56 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 3070 (8 GiB), Intel Xeon E5-2680 v4, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 610.57.04, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) at `f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b` (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `50 GiB`) |
| Context & KV cache | `32,768` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| MoE placement | `--load-mode none --cpu-moe` (all attention/trunk + `32k` KV on GPU, routed MoE experts in host RAM) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-mistral-5-nano-mxfp4-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/mistral-5-nano-mxfp4-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/mistral-5-nano-mxfp4-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-mistral-5-nano-mxfp4-8gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment mistral-5-nano-mxfp4-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"mistral-5-nano-mxfp4-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 46 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **25.6 / 25.3 / 24.8 / 24.2 / 23.6** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | **172 / 213 / 220 / 221 / 218** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 2.99 / 9.47 / 36.1 / 72.4 / 138 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **23.6** tokens/s (**25.4** per stream) |
| TTFT p50 (1 stream) | 1.65 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **5.89 GiB** (`6,029 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/):

| Manifest | Thinking on | Thinking off (`always_on` model) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | fail (`always_on` reasoning; answered `399`, no tag leak when invoked with `enable_thinking`) | pass | pass | fail (turn-2 answer exhausted 64-token budget inside reasoning despite 99.74% cached prompt tokens) | pass at 27,835 tokens (`28k` target, TTFT 142.7 s) | [JSON](bench/contract/deployment.json) |
