# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-IQ2_XS on llama.cpp, 8 GiB (1×32k)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **8,192 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **7.28 GiB** of free physical VRAM before launch.

Upgrades the 8 GiB tier to **Unsloth Dynamic 3.5 `UD-IQ2_XS`** (`12.11 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE streamed lazily via `--lazy-mode on`) with stock `llama.cpp`'s dynamic GPU MoE LRU cache (`--cpu-moe --moe-cache-mib 4096 --moe-cache-cpu-share 0`). Fits cleanly in **`6.92 GiB` peak VRAM** (`7,090 MiB`, below an 8 GB discrete card's `~7.0 GiB` ceiling), uses **8 GiB less host RAM** than `GSQ-RCO IQ3_XXS 8 GiB` (`20 GiB` vs. `28 GiB`), runs faster (`75.1` vs. `72.4 tok/s` C1 aggregate; `90.5 / 78.2 / 86.3 / 81.3 / 77.6 tok/s` across `0.5k–30k`), passes **6/6 serving contract + 3/4 probes**, and scores **244/250 (97.6%) GSM8K**, **29/30 (96.7%) Tools**, and **112/140 (80.0%) MMLU-Pro-140** (**+5.0 pts** above `dondon Q2_K_S` at the same `20 GiB` RAM floor).

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`8,192 MiB` pinned externally → `7.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver `620.70.10`, CUDA `13.5` |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `e251ff1`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at `b068eeccbecff93347583944ec4d42bca763b8ce` (`UD-IQ2_XS`: `12.11 GiB` shard 1 + `10.73 GiB` `IQ4_NL` PLE shard 2) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU --lazy-mode on --cpu-moe --moe-cache-mib 4096 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 7GiB, ram: 20GiB}`) |
| Measured | `2026-12-28` (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-ud35-iq2xs-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-ud35-iq2xs-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-ud35-iq2xs-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-ud35-iq2xs-8gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-ud35-iq2xs-8gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-ud35-iq2xs-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-ud35-iq2xs-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (under 7.28 GiB free-VRAM cap)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **90.5 / 78.2 / 86.3 / 81.3 / 77.6** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 860 / 1,077 / 1,376 / 1,423 / 1,310 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.576 / 1.88 / 5.81 / 11.2 / 23.1 s |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **75.1** tok/s aggregate (**79.6** tok/s per stream, TTFT p50 `0.395 s`, p95 `0.395 s`) |
| Peak GPU VRAM (`llama-server`) | **6.92 GiB** (`7,090 MiB` under the `7.28 GiB` cap and `7 GiB` GPU reservation) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked `2026-12-28` through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.70% / 99.76%` cached with **`31.38×`** TTFT speedup `8.92 → 0.28 / 0.25 s`, and `28k` `long_context_retrieval` PASS at `27,849` tok in `24.2 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **Accuracy (evaluated on the identical `b068eecc` `UD-IQ2_XS` + `q8_0` KV checkpoint, [artifacts](../qwen4-35b-a3b-ud35-iq2xs-12gib/bench/accuracy/)):** **244/250 (97.6%) GSM8K** (`1` truncated, `0` errors), **29/30 (96.7%) Tools** (`0` leaks, `0` errors), and **112/140 (80.0%) MMLU-Pro-140** (`112/125 = 89.6%` non-truncated).
- Full head-to-head across all UD3.5 quants: [comparisons/qwen4-35b-a3b-ud35/](../../comparisons/qwen4-35b-a3b-ud35/).
