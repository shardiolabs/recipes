# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-Q2_K_XL on llama.cpp, 12 GiB (1×32k)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **4,092 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **11.28 GiB** of free physical VRAM before launch.

Upgrades the high-accuracy 12 GiB tier over `GSQ-RCO IQ3_XXS 12 GiB` (`80.7%` MMLU-Pro-140, `243/250` GSM8K, `29/30` Tools, `26 GiB` RAM) to **Unsloth Dynamic 3.5 `UD-Q2_K_XL`** (`15.05 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE streamed lazily via `--lazy-mode on`). Scores **115/140 (82.1%) MMLU-Pro-140** (matching `ggml-org Q4_K_M` on 24 GiB), **244/250 (97.6%) GSM8K** (`0` truncated), and **30/30 (100.0%) Tools** (the first Qwen4-35B-A3B checkpoint in this repo to pass all 30 tool-call cases, at `77.6` mean tokens) — while cutting host RAM demand by **6 GiB** (`20 GiB` vs. `26 GiB`) and sustaining **`92.0 / 89.7 / 86.6 / 91.4 / 87.3 tok/s`** across `0.5k–30k` (`84.4` C1 aggregate / `89.1` per stream at `--moe-cache-mib 7808`, `10.68 GiB` peak VRAM).

A tight-VRAM companion manifest [deployment-7680.yaml](deployment-7680.yaml) (`--moe-cache-mib 7680`) trims peak VRAM to **`10.56 GiB`** (`10,810 MiB`, `69.7` C1 aggregate) when additional VRAM margin is required.

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`4,092 MiB` pinned externally → `11.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver `620.70.10`, CUDA `13.5` |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `e251ff1`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at `b068eeccbecff93347583944ec4d42bca763b8ce` (`UD-Q2_K_XL`: `15.05 GiB` shard 1 + `10.73 GiB` `IQ4_NL` PLE shard 2) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU --lazy-mode on --cpu-moe --moe-cache-mib 7808 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 11008MiB, ram: 20GiB}`) |
| Measured | `2026-12-28` (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-ud35-q2kxl-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-ud35-q2kxl-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-ud35-q2kxl-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-ud35-q2kxl-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-ud35-q2kxl-12gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-ud35-q2kxl-12gib --wait
```

## Measured through Keystone 0.6.0 (under 11.28 GiB free-VRAM cap)

| Metric | `deployment.yaml` (`--moe-cache-mib 7808`) | `deployment-7680.yaml` (`--moe-cache-mib 7680`) |
|---|---:|---:|
| Decode, `0.5k / 2k / 8k / 16k / 30k` (tok/s) | **92.0 / 89.7 / 86.6 / 91.4 / 87.3** | 75.2 / 82.8 / 80.4 / 80.8 / 76.1 |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` (tok/s) | **1,034 / 1,348 / 1,724 / 1,644 / 1,628** | 683 / 1,227 / 1,465 / 1,149 / 1,004 |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` (s) | **0.500 / 1.51 / 4.73 / 9.80 / 18.5** | 0.757 / 1.65 / 5.46 / 14.1 / 30.1 |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **84.4** agg (**89.1**/stream, TTFT p50 `0.330 s`) | 69.7 agg (75.2/stream, TTFT p50 `0.517 s`) |
| Peak GPU VRAM (`llama-server`) | **10.68 GiB** (`10,938 MiB`) | **10.56 GiB** (`10,810 MiB`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/results-7680.json](bench/results-7680.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked `2026-12-28` through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.76%` cached with **`30.51×`** (`deployment.yaml`) / **`29.79×`** (`deployment-7680.yaml`) TTFT speedup, `28k` `long_context_retrieval` PASS) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json) · [bench/contract/deployment-7680.json](bench/contract/deployment-7680.json).
- **MMLU-Pro-140:** **115 / 140 (82.1%)** (`115 / 128 = 89.8%` non-truncated, `12` truncated, `0` errors, `mean 1,128.7` tok; `10/10` economics & math) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
- **GSM8K-250:** **244 / 250 (97.6%)**, `0` truncated, `0` errors (`mean 273.4` tok) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30 / 30 (100.0%)**, `0` leaks, `0` truncated, `0` errors (`mean 77.6` tok) ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
