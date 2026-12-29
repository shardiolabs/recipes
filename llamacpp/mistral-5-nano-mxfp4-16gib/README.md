# Mistral-5-Nano (95B-A7B) Native MXFP4 on llama.cpp 1.2.0-dev, 12–16 GiB (2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7); peaks at only **9.83 GiB** VRAM (`10,064 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 11GiB`), so it fits both **12 GiB** and **16 GiB** consumer GPUs with two full `65,536`-token `q8_0` KV slots (`131,072` total context). Serves the **lossless native MXFP4** `95B-A7B` checkpoint ([`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF), `50 GiB`, 40 MoE layers) using static MoE offload (`--load-mode none --n-cpu-moe 36`), reaching **15.0–23.6 tok/s** across `0.5k–60k` (`21.5` at 0.5k, `23.6` at 2k, `15.0` dip at 30k, `21.2` at 60k) and **29.3 tok/s** aggregate across 2 concurrent streams (**5/6** contract checks pass — `thinking_on`, `tool_call`, `json_schema`, `prefix_cache` (`99.74%` cached, `60.29×` TTFT), and `56k` retrieval pass; `thinking_off` fails as always-on reasoning).

| | |
|---|---|
| Target hardware | Single 12–16 GiB consumer GPU (RTX 3060 12GB / RTX 4070 12GB / RTX 5060 Ti 16GB) + 52 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 5060 Ti (16 GiB), AMD EPYC 7763, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 620.70.06, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) at `f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b` (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `50 GiB`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE placement | `--load-mode none --n-cpu-moe 36` (all attention/trunk + 4 MoE layers + `2×64k` KV on GPU, 36 MoE layers in host RAM) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-mistral-5-nano-mxfp4-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/mistral-5-nano-mxfp4-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/mistral-5-nano-mxfp4-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-mistral-5-nano-mxfp4-16gib
```

## Why static `--n-cpu-moe` beats `--moe-cache-mib` on Mistral-5-Nano

With dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 12288`, tested on 24 GiB), Mistral-5-Nano's 40-layer routing pattern thrashes PCIe as context grows (`13.4 tok/s` at `2k` collapsing to `5.17 tok/s` at `8k` and `2.75 tok/s` at `16k`). Switching to static placement (`--load-mode none --n-cpu-moe 36`) eliminates all dynamic expert eviction/copies and sustains **15.0–23.6 tok/s** across `0.5k–60k` (dip at `30k`) (**7× faster** at `16k`!) while using less than `10 GiB` of GPU VRAM.

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment mistral-5-nano-mxfp4-16gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"mistral-5-nano-mxfp4-16gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **21.5 / 23.6 / 21.1 / 19.5 / 15.0 / 21.2** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **218 / 263 / 266 / 272 / 230 / 273** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 2.38 / 7.80 / 30.0 / 59.7 / 131 / 223 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **22.5 / 29.3** tokens/s |
| Per-stream decode median (1 / 2 streams) | **23.8 / 15.8** tokens/s |
| TTFT p50 (1 / 2 streams) | 1.31 / 2.58 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **9.83 GiB** (`10,064 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**5/6 PASS**):

| Manifest | Thinking on | Thinking off (`always_on` model) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, clean reasoning separation) | fail (`always_on` reasoning; answered `399`, no tag leak when invoked with `enable_thinking`) | pass | pass | pass (**99.74%** cached tokens; 38.69 → 0.64 s, **60.29×** speedup) | pass at 55,645 tokens (`56k` target, TTFT 234.2 s) | [JSON](bench/contract/deployment.json) |
