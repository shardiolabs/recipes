# GLM-5.3-Flash Maya-S24 IQ2_XXS_S on llama.cpp 1.2.0-dev, 48 GiB MoE-cache (2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA A100-SXM4-80GB (SM80 Ampere) as a projected **48 GiB discrete GPU fit** (**42.1–42.5 GiB** peak sampled GPU VRAM; `43,063 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 44GiB` clears Keystone 0.6.0's 8% standalone reserve on 48 GiB cards). Serves the higher-precision **Maya-S24 `IQ2_XXS_S`** 321B MoE checkpoint ([`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF), 3 shards, `88.2 GiB`) with **two 65,536-token `q8_0` KV slots** (`131,072` total context) and a `34,000 MiB` GPU MoE LRU cache (`--cpu-moe --moe-cache-mib 34000 --moe-cache-cpu-share 0`). Sustains **19.3–22.2 tok/s** decode across `0.5k–60k` prompts (**~3× faster** and **2× longer context** than the existing offloaded [48 GiB `UD-Q2_K_XL` `-cmoe` recipe](../glm-5.3-flash-q2kxl-48gib/)) while passing **6/6 serving contract checks** (`99.73%` prefix cache, `54.98×` TTFT speedup, `56k` retrieval PASS).

Other Maya tiers for GLM-5.3-Flash: [24 GiB Maya-XS](../glm-5.3-flash-maya-xs-24gib/) (`13.8–15.9 tok/s`) · [48 GiB Maya-S24 (this recipe)](.) · [80 GiB Maya-XS All-GPU](../glm-5.3-flash-maya-xs-80gib/) (`59.8–54.6 tok/s`, `125 tok/s` C4).

| | |
|---|---|
| Target hardware | Projected 48 GiB discrete GPU fit (RTX 6000 Ada / L40S / RTX PRO 5000 48GB) + 96 GiB host RAM |
| Measured on | 1x NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e), AMD EPYC 7742, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 595.112.13, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) at `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` (`Maya-S24`, 3 pinned shards, `88.2 GiB`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 34000 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-glm-5.3-flash-maya-s24-48gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/glm-5.3-flash-maya-s24-48gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/glm-5.3-flash-maya-s24-48gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-glm-5.3-flash-maya-s24-48gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment glm-53-flash-maya-s24-48gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"glm-53-flash-maya-s24-48gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **19.3 / 20.2 / 21.6 / 19.6 / 22.2 / 22.0** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **125 / 149 / 166 / 165 / 164 / 165** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 4.10 / 13.7 / 48.1 / 97.4 / 185 / 367 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **17.0 / 15.9** tokens/s |
| Per-stream decode median (1 / 2 streams) | **18.5 / 8.43** tokens/s |
| TTFT p50 (1 / 2 streams) | 2.41 / 4.48 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **42.5 GiB** (`42.1 GiB` through `30k`; `43,063 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 contract checks PASS**, **0/4** optional replay probes — `stop_clipping` returned empty reference content):

| Manifest | Thinking on | Thinking off (`always_on`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (always-on reasoning; `399`, no tag leak) | pass | pass | pass (**99.73%** cached tokens; 59.87 → 1.09 s, **54.98×** speedup) | pass at 54,120 tokens (`56k` target, TTFT 357.3 s) | [JSON](bench/contract/deployment.json) |
