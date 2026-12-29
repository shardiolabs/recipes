# Nemotron-3.5-Super-VL-120B-A12B UD-IQ3_XXS on llama.cpp 1.2.0-dev, 24 GiB MoE-cache (1×64k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 4000 Blackwell (24 GiB GDDR7). Brings **120B-A12B Nemotron-3.5-Super-VL** ([`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF), `UD-IQ3_XXS`, `55.66 GiB`) to a **single 24 GiB discrete GPU** with a full **`65,536`-token `q8_0` KV slot** using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 10240 --moe-cache-cpu-share 0`). Peaks at **18.4 GiB** VRAM (`18,812 MiB` post-benchmark `nvidia-smi`; `12 s` warm ready time), sustaining **9.62–12.3 tok/s** across `0.5k–60k` (`12.2` at 0.5k, `9.62` dip at 30k, `12.1` at 60k) (**12.8 tok/s** per-stream C1) while passing **6/6 serving contract checks + 3/4 probes** (`99.76%` prefix cache, `31.82×` TTFT speedup, **59,357-token `56k` retrieval PASS**).

Other discrete-GPU tiers for Nemotron-3.5-Super-VL: [16 GiB `UD-IQ2_M`](../nemotron-3.5-super-vl-iq2m-16gib/) (`7.16–9.50 tok/s`, `14.0 GiB`) · [24 GiB `UD-IQ3_XXS` (this recipe)](.) · [64–80 GiB All-GPU LiLiCorr](../nemotron-3.5-super-vl-iq3xxs-64gib/) (`115–78.9 tok/s`, `4×128k`, `GSM8K 242/250`, `Tools 30/30`).

| | |
|---|---|
| Target hardware | Single 24 GiB discrete GPU (RTX 3090 / RTX 4090 / RTX PRO 4000 Blackwell) + 64 GiB host RAM |
| Measured on | 1x NVIDIA RTX PRO 4000 Blackwell (24 GiB), AMD EPYC 7663, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 615.71.09, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF) at `75a5829055f69a0359085ae6bbd0a81b60bc05c6` (`UD-IQ3_XXS`, 3 shards, `55.66 GiB`) |
| Context & KV cache | `65,536` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 10240 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-nemotron-3.5-super-vl-iq3xxs-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/nemotron-3.5-super-vl-iq3xxs-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/nemotron-3.5-super-vl-iq3xxs-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-nemotron-3.5-super-vl-iq3xxs-24gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment nemotron-35-super-vl-iq3xxs-24gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"nemotron-35-super-vl-iq3xxs-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 12 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **12.2 / 12.3 / 12.0 / 10.2 / 9.62 / 12.1** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **118 / 142 / 154 / 123 / 135 / 165** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 4.22 / 14.4 / 51.7 / 129 / 223 / 365 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **12.0** tokens/s (**12.8** per stream) |
| TTFT p50 (1 stream) | 2.98 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **18.4 GiB** (`18,812 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 PASS**, 3/4 probes PASS):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.76%** cached tokens; 57.01 → 1.79 s, **31.82×** speedup) | pass at **59,357 tokens** (`56k` target, TTFT 350.4 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Serves the identical pinned `UD-IQ3_XXS` checkpoint (`unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF` @ `75a5829055f69a0359085ae6bbd0a81b60bc05c6`) qualified on the same `llama.cpp d5805a3` build in [llamacpp/nemotron-3.5-super-vl-iq3xxs-64gib](../nemotron-3.5-super-vl-iq3xxs-64gib/): **GSM8K 242/250 (96.8%)** and **Tools 30/30 (100.0%)**.
