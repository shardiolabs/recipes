# GLM-5.3-Flash Maya-XS IQ1_S on llama.cpp 1.2.0-dev, 24 GiB MoE-cache (2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 4000 Blackwell (24 GiB GDDR7). Brings **321B-parameter GLM-5.3-Flash** ([`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF), `Maya-XS` `IQ1_S`, `58.6 GiB`) down to a **single 24 GiB discrete GPU** with **two 65,536-token `q8_0` KV slots** (`131,072` total context) using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 14336 --moe-cache-cpu-share 0`). Peaks at **22.4 GiB** VRAM (`22,932 MiB` post-benchmark `nvidia-smi`), sustaining **13.8–15.9 tok/s** decode across `0.5k–60k` prompts (**~2× faster** and **2× longer context** on a 24 GiB card than the existing offloaded [64 GiB `UD-Q2_K_XL` `-cmoe` recipe](../glm-5.3-flash-q2kxl-64gib/) on A100-80GB) while passing **6/6 serving contract checks** (`99.73%` prefix cache, `37.97×` TTFT speedup, `56k` retrieval PASS).

Other Maya tiers for GLM-5.3-Flash: [24 GiB Maya-XS (this recipe)](.) · [48 GiB Maya-S24](../glm-5.3-flash-maya-s24-48gib/) (`19.3–22.2 tok/s`) · [80 GiB Maya-XS All-GPU](../glm-5.3-flash-maya-xs-80gib/) (`59.8–54.6 tok/s`, `125 tok/s` C4).

| | |
|---|---|
| Target hardware | Single 24 GiB discrete GPU (RTX 3090 / RTX 4090 / RTX PRO 4000 Blackwell) + 72 GiB host RAM |
| Measured on | 1x NVIDIA RTX PRO 4000 Blackwell (24 GiB), AMD EPYC 7663, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 615.71.09, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) at `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` (`Maya-XS`, 2 pinned shards) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 14336 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-glm-5.3-flash-maya-xs-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/glm-5.3-flash-maya-xs-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/glm-5.3-flash-maya-xs-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-glm-5.3-flash-maya-xs-24gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment glm-53-flash-maya-xs-24gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"glm-53-flash-maya-xs-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **13.9 / 14.4 / 13.8 / 14.7 / 15.9 / 15.2** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **102 / 128 / 143 / 122 / 145 / 150** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 5.03 / 16.0 / 56.7 / 132 / 208 / 404 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **13.7 / 10.9** tokens/s |
| Per-stream decode median (1 / 2 streams) | **14.7 / 5.84** tokens/s |
| TTFT p50 (1 / 2 streams) | 2.70 / 5.37 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **22.4 GiB** (`22,932 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 contract checks PASS**, **0/4** optional replay probes — `stop_clipping` returned empty reference content):

| Manifest | Thinking on | Thinking off (`always_on`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (always-on reasoning; `399`, no tag leak) | pass | pass | pass (**99.73%** cached tokens; 62.58 → 1.65 s, **37.97×** speedup) | pass at 54,120 tokens (`56k` target, TTFT 352.1 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Serves the identical pinned `Maya-XS` checkpoint (`peasantsmith/GLM-5.3-Flash-Maya-GGUF` @ `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37`) qualified on the same `llama.cpp d5805a3` build in [llamacpp/glm-5.3-flash-maya-xs-80gib](../glm-5.3-flash-maya-xs-80gib/): **GSM8K 241/250 (96.4%)** and **Tools 30/30 (100.0%)**.
