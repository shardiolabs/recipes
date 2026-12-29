# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-IQ2_XS on llama.cpp, 12 GiB (1×32k)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **4,092 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **11.28 GiB** of free physical VRAM before launch.

Upgrades the low-RAM 12 GiB tier over `dondon Q2_K_S` (`75.0%` MMLU-Pro-140) to **Unsloth Dynamic 3.5 `UD-IQ2_XS`** (`12.11 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE streamed lazily via `--lazy-mode on`) with `--cpu-moe --moe-cache-mib 7808 --moe-cache-cpu-share 0`. Fits cleanly in **`10.55 GiB` peak VRAM** (inside `11,008 MiB` and below discrete 12 GB limits), sustains **`91.7 / 89.8 / 86.7 / 81.2 / 80.8 tok/s`** across `0.5k–30k` context (`88.7 tok/s` C1 aggregate / `92.6 tok/s` per stream, **`2,245 tok/s` prefill @ 16k** — **+38% faster prefill** and **8 GiB less RAM** than `GSQ-RCO IQ3_XXS 12 GiB`), passes **6/6 serving contract + 3/4 probes**, and scores **244/250 (97.6%) GSM8K**, **29/30 (96.7%) Tools**, and **112/140 (80.0%) MMLU-Pro-140** (**+5.0 pts** above `dondon Q2_K_S`).

For peak 12 GiB accuracy (`115/140 = 82.1%` MMLU-Pro-140, `30/30` Tools) with `20 GiB` RAM, see [qwen4-35b-a3b-ud35-q2kxl-12gib](../qwen4-35b-a3b-ud35-q2kxl-12gib/).

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`4,092 MiB` pinned externally → `11.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver `620.70.10`, CUDA `13.5` |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `e251ff1`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at `b068eeccbecff93347583944ec4d42bca763b8ce` (`UD-IQ2_XS`: `12.11 GiB` shard 1 + `10.73 GiB` `IQ4_NL` PLE shard 2) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU --lazy-mode on --cpu-moe --moe-cache-mib 7808 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 11008MiB, ram: 18GiB}`) |
| Measured | `2026-12-28` (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-ud35-iq2xs-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-ud35-iq2xs-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-ud35-iq2xs-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-ud35-iq2xs-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-ud35-iq2xs-12gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-ud35-iq2xs-12gib --wait
```

## Measured through Keystone 0.6.0 (under 11.28 GiB free-VRAM cap)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **91.7 / 89.8 / 86.7 / 81.2 / 80.8** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | **1,407 / 1,995 / 2,307 / 2,245 / 2,275** tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.352 / 1.05 / 3.47 / 7.12 / 13.2 s |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **88.7** tok/s aggregate (**92.6** tok/s per stream, TTFT p50 `0.233 s`, p95 `0.249 s`) |
| Peak GPU VRAM (`llama-server`) | **10.55 GiB** (inside `11,008 MiB` reservation and `11.28 GiB` cap) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked `2026-12-28` through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.76%` cached, and `28k` `long_context_retrieval` PASS) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **GSM8K-250:** **244 / 250 (97.6%)**, `1` truncated, `0` errors (`mean 312.9` tok) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` leaks, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
- **MMLU-Pro-140:** **112 / 140 (80.0%)** (`112 / 125 = 89.6%` non-truncated, `15` truncated, `0` errors, `mean 1,218.7` tok) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
