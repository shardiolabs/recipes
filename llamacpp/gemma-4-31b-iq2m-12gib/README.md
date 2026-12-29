# Gemma 4 31B UD-IQ2_M on llama.cpp 1.2.0-dev, 12 GiB All-GPU (1×16k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 3060 (12 GiB GDDR6). Keeps all 60 dense layers of [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) (`UD-IQ2_M`) plus a `16,384`-token `q4_0` KV slot **100% GPU-resident** at **11.1 GiB** VRAM (`11,411 MiB` / `11.14 GiB` post-benchmark `nvidia-smi`; fits a headless 12 GiB card with `~877 MiB` spare but exceeds an 8% managed reserve of `11.04 GiB`, so `resources.gpu: 11.25GiB` requires a lowered reserve on 12 GiB hosts; `6 s` warm start). Delivers **14.8–12.6 tok/s** across `0.5k–14k` (**14.9 tok/s** C1 aggregate, `311 ms` TTFT), passes **6/6 serving contract checks + 3/4 probes** (`99.65%` prefix cache, `17.30×` TTFT speedup, `14k` retrieval PASS), and matches Google's official 24 GiB QAT Q4_0 checkpoint on accuracy: **244/250 (97.6%)** on GSM8K (`0` truncated, `0` errors) and **30/30 (100.0%)** on Tools-30.

Other tiers in this Gemma 4 31B ladder: [12 GiB All-GPU `UD-IQ2_M` (this recipe)](.) · [16 GiB All-GPU `UD-IQ3_XXS` + MTP](../gemma-4-31b-iq3xxs-16gib/) (`14.0 GiB`, `45.6 tok/s` C1, `GSM8K 245/250`) · [24 GiB QAT Q4_0](../gemma-4-31b-qat-24gib/) · [32 GiB vLLM NVFP4](../../vllm/gemma-4-31b-nvfp4-32gib/) · [48 GiB vLLM FP8](../../vllm/gemma-4-31b-fp8-48gib/).

| | |
|---|---|
| Target hardware | Single 12 GiB consumer GPU (RTX 3060 12GB / RTX 4070 12GB / RTX 5070 12GB) + 8 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 3060 (12 GiB), Intel Xeon E5-2696 v3, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 595.104.02, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) at `c1ac76e99d5513b141e8adde7288b85c3f9c32ec` (`gemma-4-31B-it-UD-IQ2_M.gguf`) |
| Context & KV cache | `16,384` tokens/slot × `1` slot, `q4_0` KV cache (`q8_0` KV exceeds 12 GiB by `273 MiB`), `--flash-attn on` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-gemma-4-31b-iq2m-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/gemma-4-31b-iq2m-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/gemma-4-31b-iq2m-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-gemma-4-31b-iq2m-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment gemma4-31b-iq2m-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"gemma4-31b-iq2m-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0` with `--reasoning off` (matching Gemma 4's source default; send `chat_template_kwargs: {"enable_thinking": true}` to enable thinking per request). Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 6 s |
| Decode median, 0.5k / 2k / 8k / 14k prompt | **14.8 / 14.1 / 13.4 / 12.6** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 14k | **401 / 411 / 422 / 407** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 14k | 1.25 / 5.04 / 19.0 / 34.5 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **14.9** tokens/s (**15.0** per stream) |
| TTFT p50 (1 stream) | 0.311 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **11.1 GiB** (`11,411 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-on-extra '{"chat_template_kwargs":{"enable_thinking":true}}'`, **6/6 PASS**, 3/4 probes PASS):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.65%** cached tokens; 18.46 → 1.07 s, **17.30×** speedup) | pass at 13,319 tokens (`14k` target, TTFT 32.6 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **244/250 (97.6%)**, **0 truncated**, **0 errors** ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, **0 truncated**, **0 errors** ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
