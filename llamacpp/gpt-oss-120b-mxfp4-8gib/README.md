# GPT-OSS-120B Native MXFP4 on llama.cpp 1.2.0-dev, 8 GiB MoE-cache (1×32k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 3070 (8 GiB GDDR6). Serves the **lossless official native MXFP4** 117B MoE checkpoint ([`ggml-org/gpt-oss-120b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF), `59.03 GiB`) on an **8 GiB consumer GPU** using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 3072 --moe-cache-cpu-share 0`), keeping all attention/trunk weights, one `32,768`-token `q8_0` KV slot, and `3 GiB` of hot routed experts resident in **6.06 GiB** VRAM (`6,209 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 7GiB` clears Keystone 0.6.0's 8% standalone reserve of `7.36 GiB`). Sustains a flat **5.10–4.94 tok/s** decode across `0.5k–30k` prompts (**6/6 serving contract PASS**, `99.71%` prefix cache, `16.29×` TTFT speedup) with zero quantization loss relative to the official MXFP4 weights (`GSM8K 240/250`, `Tools 30/30` established on the identical checkpoint in [vllm/gpt-oss-120b-mxfp4-80gib](../../vllm/gpt-oss-120b-mxfp4-80gib/)).

Other tiers in this GPT-OSS-120B discrete-GPU ladder: [8 GiB (this recipe)](.) · [16 GiB MoE-cache](../gpt-oss-120b-mxfp4-16gib/) (`5.77–9.57 tok/s` context / `10.6` C1 stream) · [24 GiB MoE-cache](../gpt-oss-120b-mxfp4-24gib/) (`30.1–32.4 tok/s`) · [80 GiB vLLM BF16 KV](../../vllm/gpt-oss-120b-mxfp4-80gib/).

| | |
|---|---|
| Target hardware | Single 8 GiB consumer GPU (RTX 3070 / RTX 4060 / RTX 5060) + 68 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 3070 (8 GiB), Intel Xeon E5-2680 v4, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 610.57.04, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/gpt-oss-120b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF) at `f59990363fbbb67f01bce03e5e7bf0929e3e320b` (`gpt-oss-120b-MXFP4.gguf`, `59.03 GiB`) |
| Context & KV cache | `32,768` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 3072 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-gpt-oss-120b-mxfp4-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/gpt-oss-120b-mxfp4-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/gpt-oss-120b-mxfp4-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-gpt-oss-120b-mxfp4-8gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment gpt-oss-120b-mxfp4-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"gpt-oss-120b-mxfp4-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **5.10 / 5.07 / 5.01 / 4.99 / 4.94** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | 72.5 / 104 / 109 / 111 / 113 tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 6.85 / 20.0 / 73.4 / 144 / 267 s |
| Concurrency aggregate median (1 stream, 5 rounds, 512 tok) | **4.67** tokens/s (**4.90** per stream) |
| TTFT p50 (1 stream) | 5.51 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **6.06 GiB** (`6,209 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 contract checks PASS**, **2/4** optional replay probes):

| Manifest | Thinking on | Thinking off (`reasoning_effort_low`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`) | pass | pass | pass (**99.71%** cached tokens; 73.48 → 4.51 s, **16.29×** speedup) | pass at 25,423 tokens (`28k` target, TTFT 229.7 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Serves the lossless native MXFP4 weights (`ggml-org/gpt-oss-120b-GGUF`) with no additional weight quantization; accuracy matches the official MXFP4 checkpoint benchmarked in [vllm/gpt-oss-120b-mxfp4-80gib](../../vllm/gpt-oss-120b-mxfp4-80gib/): **GSM8K 240/250 (96.0%)** and **Tools 30/30 (100.0%)**.
