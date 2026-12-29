# Qwen3.8-27B UD-Q2_K_XL on llama.cpp 1.2.0-dev, 12 GiB All-GPU (1×32k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 3060 (12 GiB GDDR6). Keeps all 64 dense layers of [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (`UD-Q2_K_XL`) plus a full `32,768`-token `q8_0` KV slot **100% GPU-resident** at **10.2 GiB** VRAM (`10,401 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 11008MiB` clears Keystone 0.6.0's 8% standalone reserve of `11.04 GiB`), hitting **19.7–15.6 tok/s** decode across `0.5k–30k` prompts (**19.4 tok/s** C1 aggregate, `489 ms` TTFT) while passing **6/6 serving contract checks** (`99.73%` prefix cache, `28.22×` TTFT speedup, `28k` retrieval PASS) and scoring **239/250 (95.6%)** on GSM8K and **29/30 (96.7%)** on Tools-30.

| | |
|---|---|
| Target hardware | Single 12 GiB consumer GPU (RTX 3060 12GB / RTX 4070 12GB / RTX 5070 12GB) + 8 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 3060 (12 GiB), Intel Xeon E5-2696 v3, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 595.104.02, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` (`Qwen3.8-27B-UD-Q2_K_XL.gguf`) |
| Context & KV cache | `32,768` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3.8-27b-q2kxl-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3.8-27b-q2kxl-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3.8-27b-q2kxl-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3.8-27b-q2kxl-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment qwen38-27b-q2kxl-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen38-27b-q2kxl-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **19.7 / 19.4 / 18.4 / 17.3 / 15.6** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | **424 / 512 / 536 / 520 / 485** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 1.17 / 3.98 / 14.9 / 30.8 / 62.2 s |
| Concurrency aggregate median (1 stream, 5 rounds, 512 tok) | **19.4** tokens/s (**19.7** per stream) |
| TTFT p50 (1 stream) | 0.489 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **10.2 GiB** (`10,401 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 contract checks PASS**, **3/4** optional replay probes):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.73%** cached tokens; 15.07 → 0.53 s, **28.22×** speedup) | pass at 27,838 tokens (`28k` target, TTFT 56.6 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **239/250 (95.6%)**, 6 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29/30 (96.7%)**, 29/30 valid JSON, 29/30 right function, 29/30 required args, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
