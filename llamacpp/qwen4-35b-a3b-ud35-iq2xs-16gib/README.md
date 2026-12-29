# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-IQ2_XS on llama.cpp, 16 GiB (All-GPU)

Measured through published Keystone `0.6.0` on an **NVIDIA GeForce RTX 4090 Laptop 16 GB** (`14.7 GiB` Keystone managed discrete GPU ceiling) using stock `llama.cpp` `1.2.0-dev` (`e251ff1`).

Upgrades the 16 GiB all-GPU tier over both old `UD-IQ2_S` (`239/250` GSM8K, `15.17 GiB` at `8×16k`) and `GSQ-RCO Q3_K_XXS` (`4×16k`, `24 GiB` RAM, `243/250` GSM8K) to **Unsloth Dynamic 3.5 `UD-IQ2_XS`** (`12.11 GiB` GPU weights + `10.73 GiB` `IQ4_NL` PLE streamed lazily via `--lazy-mode on`). Fits **4 concurrent 32k slots (`4×32k` = 131k total KV)** all-GPU in **`14.07 GiB` `llama-server` VRAM** (`14.18 GiB` whole-card) with only `14 GiB` host RAM — sustaining **`107 / 105 / 98.1 / 100 / 98.2 tok/s`** across `0.5k–30k` (`4,317 tok/s` prefill @ 16k), **`104 C1 / 172 C2 / 252 C4`** aggregate (`66.8 tok/s` per stream @ C4), **244/250 (97.6%) GSM8K**, **112/140 (80.0%) MMLU-Pro-140** (`89.6%` non-truncated), **29/30 (96.7%) Tools**, and **6/6 contract + 3/4 probes PASS**.

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`14.7 GiB` Keystone managed ceiling), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver `620.70.10`, CUDA `13.5` |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `e251ff1`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at `b068eeccbecff93347583944ec4d42bca763b8ce` (`UD-IQ2_XS`: `12.11 GiB` shard 1 + `10.73 GiB` `IQ4_NL` PLE shard 2) |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 14.5GiB, ram: 14GiB}`) |
| Measured | `2026-12-28` (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-ud35-iq2xs-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-ud35-iq2xs-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-ud35-iq2xs-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-ud35-iq2xs-16gib
```

## Variants

| Manifest | Layout / Spec | Decode `0.5k–30k` (tok/s) | Concurrency agg (tok/s) | Prefill @ 16k | Peak VRAM (`llama-server`) | When to pick |
|---|---|---|---:|---:|---:|---|
| [deployment.yaml](deployment.yaml) | **`4×32k`**, Q8 KV (all-GPU) | **107 / 105 / 98.1 / 100 / 98.2** | **104 C1 / 172 C2 / 252 C4** (`66.8`/stream) | **4,317 tok/s** | **14.1 GiB** | **Default 16 GiB pick:** 32k context per slot, 4 concurrent streams, `14 GiB` RAM |
| [deployment-8x16k.yaml](deployment-8x16k.yaml) | **`8×16k`**, Q8 KV (all-GPU) | 103 / 98.5 / 93.9 / 97.8 (`0.5k–16k`) | 97.5 C1 / 156 C2 / 233 C4 / **314 C8** (`42.5`/stream) | 4,315 tok/s | **14.2 GiB** | **High-concurrency C8** (`+17 tok/s` faster, `-0.96 GiB` VRAM, `+5` GSM8K vs. old `UD-IQ2_S 8×16k`) |
| [deployment-mtp2.yaml](deployment-mtp2.yaml) | **`1×32k` + MTP `n=2`**, Q8 KV | **134 / 130 / 137 / 122 / 129** | **117 C1** (`122`/stream, $\tau=2.21$) | 3,578 tok/s | **13.0 GiB** | **Fastest single-stream decode** (`+22–40%` sweep decode; slower TTFT at long context) |

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-ud35-iq2xs-16gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-ud35-iq2xs-16gib --wait
```

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/results-8x16k.json](bench/results-8x16k.json) · [bench/results-mtp2.json](bench/results-mtp2.json).

![Context decode speed across 16 GiB UD-IQ2_XS variants](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract & accuracy

Checked `2026-12-28` through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract (`4×32k` and `1×32k + MTP n=2`; `8×16k` serves the identical `b068eecc` weights & `q8_0` KV cache):** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.76%` cached with `11.67×–11.79×` TTFT speedup, `28k` `long_context_retrieval` PASS in `6.9–7.3 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json) · [bench/contract/deployment-mtp2.json](bench/contract/deployment-mtp2.json).
- **GSM8K-250:** **244 / 250 (97.6%)**, `1` truncated, `0` errors (`mean 312.9` tok) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` leaks, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
- **MMLU-Pro-140:** **112 / 140 (80.0%)** (`112 / 125 = 89.6%` non-truncated, `15` truncated, `0` errors, `mean 1,218.7` tok) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
