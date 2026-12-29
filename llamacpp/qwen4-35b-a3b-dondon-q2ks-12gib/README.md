# Qwen4-35B-A3B dondon Q2_K_S on llama.cpp, 12 GiB (1×32k, 16 GiB RAM)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **4,092 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **11,549 MiB (11.28 GiB)** of free physical VRAM before launch. Decode speed reflects this laptop's GPU and host-memory bandwidth rather than a specific physical 12 GB card's; the memory cap enforces the 12 GiB discrete VRAM fit.

Lower-RAM, faster-prefill companion to [qwen4-35b-a3b-gsq-iq3xxs-12gib](../qwen4-35b-a3b-gsq-iq3xxs-12gib/): uses [`kaitchup/Qwen4-35B-A3B-dondon-GGUF`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) **`Q2_K_S`** (`12.97 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE = `23.70 GiB` total, **11 GiB smaller** than `GSQ-RCO-IQ3_XXS + ngram-Q8_0`; rated in the BF16 tier at `72.4` vs. `73.2` BF16 / `1.24×` tokens in [Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)). Runs in **`16 GiB` reserved host RAM** and **`10.65 GiB` peak VRAM** via `--cpu-moe --moe-cache-mib 7936`, sustains **`101 / 99.6 / 98.3 / 97.9 / 97.7 tok/s`** flat across `0.5k–30k` context (`98.3 tok/s` C1 aggregate / `102 tok/s` per stream, **`2,683 tok/s`** prefill at 30k), passes **6/6 serving contract** + **3/4 probes**, and scores **243/250 (97.2%) GSM8K**, **29/30 (96.7%) Tools**, and **105/140 (75.0%) MMLU-Pro-140** (`105/123 = 85.4%` non-truncated; `+4.3 pts` and `−15%` fewer completion tokens than `UD-IQ1_S` `99/140`).

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`4,092 MiB` pinned externally → `11.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver 620.70.10, CUDA 13.5 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `5c9cd37`, `-DGGML_CUDA=ON`) |
| Model | [`kaitchup/Qwen4-35B-A3B-dondon-GGUF`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) at `c0e7b2d852e277dea59663d4234e32fd4415c8aa` (`Q2_K_S`: two shards, `23.70 GiB` total — `12.97 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU,token_embd.weight=CPU --cpu-moe --moe-cache-mib 7936 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 11008MiB, ram: 16GiB}`) |
| Measured | 2026-12-25 (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-dondon-q2ks-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-dondon-q2ks-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-dondon-q2ks-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-dondon-q2ks-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (under 11.28 GiB free-VRAM cap)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **101 / 99.6 / 98.3 / 97.9 / 97.7** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | **1,561 / 2,152 / 2,630 / 2,677 / 2,683** tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.320 / 0.939 / 3.04 / 6.06 / 11.3 s |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **98.3** tok/s aggregate (**102** tok/s per stream, TTFT p50 `0.206 s`, p95 `0.225 s`) |
| Peak GPU VRAM (`llama-server`) | **10.65 GiB** (`10,902 MiB` under the `11.28 GiB` cap and `11,008 MiB` GPU reservation) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked 2026-12-25 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.76%` cached with **`21.62×`** TTFT speedup `4.16 → 0.19 / 0.18 s`, and `28k` `long_context_retrieval` PASS at `27,849` tok in `13.8 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true` at `99.59%` cache reuse, `long_context_coherence` `unique_4gram_ratio: 1.0`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **GSM8K-250:** **243 / 250 (97.2%)**, `0` truncated, `0` errors (`mean 270.0` / `median 250.5` / `max 754` tok; evaluated on the identical `c0e7b2d8` `Q2_K_S` + `q8_0` KV checkpoint via `llama-server` alias `dondon-q2ks`, `concurrency: 2`, [bench/accuracy/method.json](bench/accuracy/method.json)) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` markup leaks, `0` truncated, `0` errors (`mean 95.3` tok) ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
- **MMLU-Pro-140:** **105 / 140 (75.0%)** (`105 / 123 = 85.4%` non-truncated), `17` truncated, `0` errors (`mean 1,238.3` / `median 708.5` tok) — ahead of `UD-IQ1_S` (`99/140`, `70.7%`, `24` truncated, `mean 1,453.0` tok, [iq1s artifact](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy/mmlu_pro.json)); for higher hard-task accuracy (`113/140`, `80.7%`, `mean 1,047.0` tok) on hosts with `26 GiB` RAM, see [qwen4-35b-a3b-gsq-iq3xxs-12gib](../qwen4-35b-a3b-gsq-iq3xxs-12gib/) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
