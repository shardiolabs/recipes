# Nemotron-3.5-Super-VL-120B-A12B UD-IQ2_M on llama.cpp 1.2.0-dev, 16 GiB MoE-cache (1×64k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7). Brings **120B-A12B Nemotron-3.5-Super-VL** ([`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF), `UD-IQ2_M`, `52.04 GiB`) down to a **single 16 GiB consumer GPU** with a full **`65,536`-token `q8_0` KV slot** using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 6144 --moe-cache-cpu-share 0`). Peaks at **14.0 GiB** VRAM (`14,384 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 14.5GiB` clears Keystone 0.6.0's 8% standalone reserve of `14.7 GiB`), sustaining **7.16–9.50 tok/s** across `0.5k–60k` prompts while passing **6/6 serving contract checks + 3/4 probes** (`99.76%` prefix cache, `29.52×` TTFT speedup, **59,357-token `56k` retrieval PASS**).

Other discrete-GPU tiers for Nemotron-3.5-Super-VL: [16 GiB `UD-IQ2_M` (this recipe)](.) · [24 GiB `UD-IQ3_XXS`](../nemotron-3.5-super-vl-iq3xxs-24gib/) (`9.62–12.3 tok/s`, `18.4 GiB`) · [64–80 GiB All-GPU LiLiCorr](../nemotron-3.5-super-vl-iq3xxs-64gib/) (`115–78.9 tok/s`, `4×128k`, `GSM8K 242/250`, `Tools 30/30`).

| | |
|---|---|
| Target hardware | Single 16 GiB consumer GPU (RTX 4060 Ti 16GB / RTX 4080 / RTX 5060 Ti 16GB / RTX 5080) + 56 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 5060 Ti (16 GiB), AMD EPYC 7763, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 620.70.06, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF) at `75a5829055f69a0359085ae6bbd0a81b60bc05c6` (`UD-IQ2_M`, 3 shards, `52.04 GiB`) |
| Context & KV cache | `65,536` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 6144 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-nemotron-3.5-super-vl-iq2m-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/nemotron-3.5-super-vl-iq2m-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/nemotron-3.5-super-vl-iq2m-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-nemotron-3.5-super-vl-iq2m-16gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment nemotron-35-super-vl-iq2m-16gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"nemotron-35-super-vl-iq2m-16gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **8.33 / 8.18 / 7.16 / 9.50 / 8.15 / 7.91** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | 95.2 / 115 / 103 / 111 / 130 / 110 tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 5.21 / 17.4 / 77.3 / 143 / 233 / 550 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **7.42** tokens/s (**7.85** per stream) |
| TTFT p50 (1 stream) | 4.11 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **14.0 GiB** (`14,384 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 PASS**, 3/4 probes PASS):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.76%** cached tokens; 73.67 → 2.50 s, **29.52×** speedup) | pass at **59,357 tokens** (`56k` target, TTFT 484.2 s) | [JSON](bench/contract/deployment.json) |
