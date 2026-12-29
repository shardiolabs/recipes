# Nemotron-3.5-Super-VL-120B-A12B UD-IQ3_XXS + LiLiCorr on llama.cpp 1.2.0-dev, 80 GiB All-GPU (4×128k)

Measured through Keystone 0.6.0 on a single NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e). Keeps all 120B parameters of [`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF) (`UD-IQ3_XXS`, `55.66 GiB`), the `1.20 GiB` **LiLiCorr NVFP4** speculative drafter (`--spec-type draft-lilicorr --spec-draft-n-max 5`), and **four 131,072-token `q8_0` KV slots** (`524,288` total context tokens) **100% GPU-resident** at **63.6 GiB** peak VRAM (`65,109 MiB` post-benchmark `nvidia-smi`). Delivers **115–78.9 tok/s** single-stream decode across **`0.5k–110k`** context (**108 / 120 / 130 tok/s** aggregate across `1/2/4` streams, **54.7% acceptance**, **$\tau = 3.70$ tokens/verify**), passes **6/6 serving contract checks + 3/4 probes** (`99.76%` prefix cache, `21.26×` TTFT speedup, **101,741-token `96k` retrieval PASS**), and scores **242/250 (96.8%)** on GSM8K and **30/30 (100.0%)** on Tools-30.

Other discrete-GPU tiers for Nemotron-3.5-Super-VL: [16 GiB `UD-IQ2_M` MoE-cache](../nemotron-3.5-super-vl-iq2m-16gib/) (`7.16–9.50 tok/s`, `14.0 GiB`) · [24 GiB `UD-IQ3_XXS` MoE-cache](../nemotron-3.5-super-vl-iq3xxs-24gib/) (`9.62–12.3 tok/s`, `18.4 GiB`) · [64–80 GiB All-GPU LiLiCorr (this recipe)](.) · [GB10 SGLang NVFP4](../../sglang/nemotron-3.5-super-vl-120b-a12b-mtp-gb10/).

| | |
|---|---|
| Target hardware | Single 80 GiB discrete GPU (A100-80GB / H100-80GB / RTX PRO 6000 96GB; tight 64 GiB fit with reduced slots) + 8 GiB host RAM |
| Measured on | 1x NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e), AMD EPYC 7742, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 595.112.13, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF) at `75a5829055f69a0359085ae6bbd0a81b60bc05c6` (`UD-IQ3_XXS`, 3 shards, `55.66 GiB`) |
| Drafter | `LiLiCorr/lilicorr-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.gguf` (`1.20 GiB`, same repo & revision; `--spec-type draft-lilicorr --spec-draft-n-max 5`) |
| Context & KV cache | `131,072` tokens/slot × `4` slots (`524,288` total KV), `q8_0` KV cache, `--flash-attn on` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-nemotron-3.5-super-vl-iq3xxs-64gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/nemotron-3.5-super-vl-iq3xxs-64gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/nemotron-3.5-super-vl-iq3xxs-64gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-nemotron-3.5-super-vl-iq3xxs-64gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment nemotron-35-super-vl-iq3xxs-64gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"nemotron-35-super-vl-iq3xxs-64gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **115 / 109 / 109 / 100.0 / 105 / 97.9 / 78.9** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **820 / 1,127 / 1,264 / 1,294 / 1,301 / 1,289 / 1,255** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.595 / 1.81 / 6.32 / 12.3 / 23.2 / 47.0 / 88.4 s |
| Concurrency aggregate median (1 / 2 / 4 streams, 3 rounds, 512 tok) | **108 / 120 / 130** tokens/s |
| Per-stream decode median (1 / 2 / 4 streams) | **115 / 65.0 / 37.4** tokens/s |
| LiLiCorr draft acceptance / $\tau$ (1 / 2 / 4 streams) | **54.7% ($\tau=3.70$) / 53.9% ($\tau=3.67$) / 48.9% ($\tau=3.42$)** |
| TTFT p50 (1 / 2 / 4 streams) | 0.298 / 0.511 / 1.05 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **63.6 GiB** (`65,109 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 PASS**, 3/4 probes PASS):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.76%** cached tokens; 6.91 → 0.33 s, **21.26×** speedup) | pass at **101,741 tokens** (`96k` target, TTFT 81.3 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **242/250 (96.8%)**, 4 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
