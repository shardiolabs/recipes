# Gemma 4 31B UD-IQ3_XXS + MTP on llama.cpp 1.2.0-dev, 16 GiB All-GPU (1×32k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7). Keeps all 60 dense layers of [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) (`UD-IQ3_XXS`), the native **MTP** speculative drafter (`--spec-type draft-mtp --spec-draft-n-max 2`), and a full `32,768`-token `q8_0` KV slot **100% GPU-resident** at **14.0 GiB** VRAM (`14,380 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 14.5GiB` clears Keystone 0.6.0's 8% standalone reserve of `14.7 GiB`). Delivers **43.0–28.7 tok/s** across `0.5k–30k` (**45.6 tok/s** C1 aggregate / **46.2 tok/s** per-stream, **67.6% MTP acceptance**, **$\tau = 2.34$**, `169 ms` TTFT), passes **6/6 serving contract checks + 3/4 probes** (`99.65%` prefix cache, `9.12×` TTFT speedup, `28k` retrieval PASS), and scores **245/250 (98.0%)** on GSM8K (`0` truncated, `0` errors) and **30/30 (100.0%)** on Tools-30 — matching or exceeding Google's 24 GiB QAT Q4_0 checkpoint.

Other tiers in this Gemma 4 31B ladder: [12 GiB All-GPU `UD-IQ2_M`](../gemma-4-31b-iq2m-12gib/) (`11.1 GiB`, `GSM8K 244/250`) · [16 GiB All-GPU `UD-IQ3_XXS` + MTP (this recipe)](.) · [24 GiB QAT Q4_0](../gemma-4-31b-qat-24gib/) · [32 GiB vLLM NVFP4](../../vllm/gemma-4-31b-nvfp4-32gib/) · [48 GiB vLLM FP8](../../vllm/gemma-4-31b-fp8-48gib/).

| | |
|---|---|
| Target hardware | Single 16 GiB consumer GPU (RTX 4060 Ti 16GB / RTX 4080 / RTX 5060 Ti 16GB / RTX 5080) + 8 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 5060 Ti (16 GiB), AMD EPYC 7763, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 620.70.06, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) at `c1ac76e99d5513b141e8adde7288b85c3f9c32ec` (`gemma-4-31B-it-UD-IQ3_XXS.gguf`) |
| Drafter | `mtp-gemma-4-31B-it.gguf` (same repo & revision; `--spec-type draft-mtp --spec-draft-n-max 2`) |
| Context & KV cache | `32,768` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-gemma-4-31b-iq3xxs-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/gemma-4-31b-iq3xxs-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/gemma-4-31b-iq3xxs-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-gemma-4-31b-iq3xxs-16gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment gemma4-31b-iq3xxs-16gib-mtp --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"gemma4-31b-iq3xxs-16gib-mtp","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0` with `--reasoning off` (matching Gemma 4's source default; send `chat_template_kwargs: {"enable_thinking": true}` to enable thinking per request). Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **43.0 / 40.5 / 34.8 / 35.1 / 28.7** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | **574 / 573 / 759 / 751 / 671** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 0.841 / 3.56 / 10.5 / 21.3 / 45.0 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **45.6** tokens/s (**46.2** per stream) |
| MTP draft acceptance / $\tau$ (1 stream) | **67.6% ($\tau=2.34$)** |
| TTFT p50 (1 stream) | 0.169 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **14.0 GiB** (`14,380 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-on-extra '{"chat_template_kwargs":{"enable_thinking":true}}'`, **6/6 PASS**, 3/4 probes PASS):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.65%** cached tokens; 9.97 → 1.09 s, **9.12×** speedup) | pass at 26,606 tokens (`28k` target, TTFT 38.5 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **245/250 (98.0%)**, **0 truncated**, **0 errors** ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, **0 truncated**, **0 errors** ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
