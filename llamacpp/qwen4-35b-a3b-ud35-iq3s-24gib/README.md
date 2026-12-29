# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-IQ3_S on llama.cpp, 24 GiB (4×32k / 8×16k)

Validated through published Keystone `0.6.0` on a unified-memory **NVIDIA GB10 128 GB** (projected 24 GiB discrete GPU fit from `17.10 GiB` non-PLE backbone + `~1.4–1.7 GiB` Q8_0 KV/state/compute → **`~18.5–18.8 GiB` discrete GPU VRAM**, leaving `3+ GiB` of headroom inside a 24 GB card's `~21.75 GiB` managed limit; `10.73 GiB` `IQ4_NL` PLE shard streamed lazily on CPU via `--lazy-mode on`).

Upgrades the 24 GiB tier over old `UD-IQ4_XS` (`242/250` GSM8K, `192 tok/s` C8 on GB10) and trims projected discrete VRAM by **`~3.6 GiB`** compared to `ggml-org Q4_K_M 4×32k` (`~18.5 GiB` vs. `22.14 GiB`, leaving `3+ GiB` headroom inside strict 24 GB managed limits) while setting a **new high of 119/140 (85.0%) on `MMLU-Pro-140`** (`119/131 = 90.8%` non-truncated, only `9` truncated, **`1,053.4` mean completion tokens** — lowest among the six UD3.5 quants and `+2.9 pts` above `ggml-org Q4_K_M` `115/140`). On identical GB10 hardware, `UD-IQ3_S 8×16k` reaches **`218 tok/s` C8** (**+13.5%** faster than `UD-IQ4_XS` `192 tok/s` and **+6.3%** faster than `UD-Q3_K_XL` `205 tok/s`).

| | |
|---|---|
| Target tier | 24 GiB discrete GPU (`~18.5–18.8 GiB` projected VRAM, `resources: {gpu: 20.5GiB, ram: 16GiB}` default / `{gpu: 21GiB, ram: 16GiB}` C8) |
| Validated on | 1× NVIDIA GB10 128 GB unified memory (`24.8–25.8 GiB` total unified memory), aarch64 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `e251ff1`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at `b068eeccbecff93347583944ec4d42bca763b8ce` (`UD-IQ3_S`: `17.10 GiB` shard 1 + `10.73 GiB` `IQ4_NL` PLE shard 2) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | `2026-12-28` (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-ud35-iq3s-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-ud35-iq3s-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-ud35-iq3s-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-ud35-iq3s-24gib
```

## Variants

| Manifest | Layout | Decode `0.5k–30k` (GB10, tok/s) | Concurrency agg (GB10, tok/s) | Total unified (GB10) | Projected discrete VRAM |
|---|---|---|---:|---:|---:|
| [deployment.yaml](deployment.yaml) | **`4×32k`**, Q8 KV | **64.9 / 63.8 / 60.6 / 60.1 / 59.4** | **62.8 C1 / 107 C2 / 159 C4** (`41.0`/stream) | **24.8 GiB** | **~18.5 GiB** |
| [deployment-8x16k.yaml](deployment-8x16k.yaml) | **`8×16k`**, Q8 KV | **65.2 / 63.6 / 60.2 / 61.2** (`0.5k–16k`) | **64.3 C1 / 108 C2 / 158 C4 / 218 C8** (`28.3`/stream) | **25.8 GiB** | **~18.8 GiB** |

*(Discrete 24 GB cards such as RTX 3090 / RTX 4090 have 3.4–3.7× the memory bandwidth of GB10; see [qwen4-35b-a3b-q4km-24gib](../qwen4-35b-a3b-q4km-24gib/) for RTX 3090 discrete decode reference.)*

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-ud35-iq3s-24gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-ud35-iq3s-24gib --wait
```

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/results-8x16k.json](bench/results-8x16k.json).

![Context decode speed on GB10](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput on GB10](bench/charts/concurrency-aggregate_tps.png)

## Serving contract & accuracy

Checked `2026-12-28` through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000` / `13000`, `--replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract (`4×32k` and `8×16k`):** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.76%` cached with `28.29×` (`4×32k`) / `28.39×` (`8×16k`) TTFT speedup, `28k` / `13k` `long_context_retrieval` PASS) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json) · [bench/contract/deployment-8x16k.json](bench/contract/deployment-8x16k.json).
- **MMLU-Pro-140:** **119 / 140 (85.0%)** (`119 / 131 = 90.8%` non-truncated, only `9` truncated, `0` errors, **`mean 1,053.4` tok**; `10/10` business, economics, math) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
- **GSM8K-250:** **241 / 250 (96.4%)**, `0` truncated, `0` errors (`mean 278.3` tok) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` leaks, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
