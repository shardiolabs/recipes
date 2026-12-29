# GPT-OSS-20B MXFP4 on llama.cpp, 12 GiB (1×32k MoE-cache)

Measured through published Keystone `0.6.0` on a physical **12 GB NVIDIA GeForce RTX 3060** using stock `llama.cpp` `1.2.0-dev` (`d5805a3`) with dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 8192 --moe-cache-cpu-share 0`).

Fits the untouched native MXFP4 checkpoint (`11.28 GiB`) and a full `1×32,768` `q8_0` KV cache in **`10.0 GiB` peak VRAM** (`0.85 GiB` lower than static `--n-cpu-moe 2`, which previously measured `86.9–72.6 tok/s` / `83.2 C1` on an RTX 4090 Laptop under a 12 GiB cap — different GPU class than this RTX 3060), delivering **`59.3 / 61.0 / 53.3 / 53.5 / 43.9 tok/s`** across `0.5k–30k` context (`58.6 tok/s` C1 aggregate / `61.4 tok/s` per stream, `1,392 tok/s` peak prefill) and passing **6/6 serving contract** on a real 12 GB consumer card.

For **8 concurrent streams** under 12 GiB, see [gpt-oss-20b-mxfp4-12gib-8x16k](../gpt-oss-20b-mxfp4-12gib-8x16k/). For **8 GiB** and **16 GiB** cards, see [8 GiB 1×32k](../gpt-oss-20b-mxfp4-8gib/) and [16 GiB 8×16k](../gpt-oss-20b-mxfp4-16gib/).

| | |
|---|---|
| Hardware | 1× NVIDIA GeForce RTX 3060 12 GB (SM86), x86_64 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) at `41e8a94d15d62070b36cf4553a0250717ecf46b8` (`gpt-oss-20b-MXFP4.gguf`, `11.28 GiB`) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| MoE cache | `--cpu-moe --moe-cache-mib 8192 --moe-cache-cpu-share 0` (`resources: {gpu: 10.5GiB, ram: 18GiB}`) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 (`shardiolabs-bench 0.3.2` & `--replay-probes` contract; benchmarked under alias `gpt-oss-20b-12gib-moecache`); accuracy inherited from identical native MXFP4 checkpoint |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-gpt-oss-20b-mxfp4-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/gpt-oss-20b-mxfp4-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/gpt-oss-20b-mxfp4-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-gpt-oss-20b-mxfp4-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/gpt-oss-20b-mxfp4-12gib/deployment.yaml
keystone start deployment gpt-oss-20b-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"gpt-oss-20b-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (RTX 3060 12 GB)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **59.3 / 61.0 / 53.3 / 53.5 / 43.9** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 1,030 / 1,290 / 1,392 / 1,370 / 1,285 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.491 / 1.59 / 5.80 / 11.7 / 23.5 s |
| Concurrency C1 (512 tok, 5 rounds) | **58.6** tok/s aggregate (**61.4** tok/s per stream, TTFT p50 `0.419 s`, p95 `0.490 s`) |
| Peak GPU VRAM (`nvidia-smi`) | **10.0 GiB** (`0.85 GiB` lower than static `--n-cpu-moe 2`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract & accuracy

Checked 2026-12-24 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_low --prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`): **6/6 core PASS** (`thinking_on`, `thinking_off` via `reasoning_effort: low`, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.67%` cached with **`19.80×`** TTFT speedup `5.71 → 0.29 s`, and `28k` `long_context_retrieval` PASS in `22.0 s`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).

Serves the identical pinned `gpt-oss-20b-MXFP4.gguf` checkpoint (`41e8a94d`) and `q8_0` KV setting quality-gated in [gpt-oss-20b-mxfp4-16gib](../gpt-oss-20b-mxfp4-16gib/#accuracy): **GSM8K 239/250 (95.6%, 0 truncated)**, **Tools 30/30**, **HumanEval 153/164 (93.3%, 0 truncated)**.
