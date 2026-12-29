# Qwen4-35B-A3B GSQ-RCO IQ3_XXS on llama.cpp, 12 GiB (1×32k)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **4,092 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **11,549 MiB (11.28 GiB)** of free physical VRAM before launch. Decode speed reflects this laptop's GPU and host-memory bandwidth rather than a specific physical 12 GB card's; the memory cap enforces the 12 GiB discrete VRAM fit.

Upgrades the 12 GiB tier to **BF16-level accuracy** using ISTA-DASLab's 3.25 bpw **`GSQ-RCO IQ3_XXS`** (`14.47 GiB` backbone + `20.27 GiB` `Q8_0` PLE streamed lazily via `--lazy-mode on`) with stock `llama.cpp`'s dynamic GPU MoE LRU cache (`--cpu-moe --moe-cache-mib 7936 --moe-cache-cpu-share 0`). Fits cleanly in **`10.58 GiB` peak VRAM** (`10,832 MiB`, inside `11,008 MiB`), sustains **`86.6 / 90.9 / 87.4 / 92.9 / 85.1 tok/s`** across `0.5k–30k` context (`83.1 tok/s` C1 aggregate / `87.0 tok/s` per stream), passes **6/6 serving contract** (`thinking_off` `19*21=399`, `99.76%` prefix cache, `28k` retrieval) + **3/4 probes** (branched prefix replay and 28k coherence), and scores **243/250 (97.2%) GSM8K** (`0` truncated, `mean 261.8` / `max 667` tok), **29/30 (96.7%) Tools**, and **113/140 (80.7%) MMLU-Pro-140** (`113/129 = 87.6%` non-truncated).

> **Why `GSQ-RCO IQ3_XXS` over `UD-IQ1_S` or `GSQ-RCO IQ2_S`?** Independent 5-benchmark evaluations across coding, science, and long-horizon agentic tasks ([Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)) show `GSQ-RCO IQ3_XXS` matching the BF16 baseline (`73.8` vs. `73.2`, `1.07×` tokens), whereas `GSQ-RCO IQ2_S` drops to `67.6` (`1.26×` tokens) and `UD-IQ1_S` collapses to `52.4` with `2.31×` thinking-token inflation. Keeping `--spec-type` off dedicates the full `7,936 MiB` cache budget to the larger `IQ3_XXS` MoE experts under the 12 GiB cap.

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`4,092 MiB` pinned externally → `11.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver 620.70.10, CUDA 13.5 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `5c9cd37`, `-DGGML_CUDA=ON`) |
| Model | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` `14.47 GiB` + `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` `20.27 GiB` PLE) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU --lazy-mode on --cpu-moe --moe-cache-mib 7936 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 11008MiB, ram: 26GiB}`) |
| Measured | 2026-12-25 (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-gsq-iq3xxs-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-gsq-iq3xxs-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-gsq-iq3xxs-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-gsq-iq3xxs-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (under 11.28 GiB free-VRAM cap)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **86.6 / 90.9 / 87.4 / 92.9 / 85.1** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 800 / 1,304 / 1,907 / 1,630 / 1,651 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.618 / 1.61 / 4.27 / 9.80 / 18.2 s |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **83.1** tok/s aggregate (**87.0** tok/s per stream, TTFT p50 `0.308 s`, p95 `0.484 s`) |
| Peak GPU VRAM (`llama-server`) | **10.58 GiB** (`10,832 MiB` under the `11.28 GiB` cap and `11,008 MiB` GPU reservation) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked 2026-12-25 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.76%` cached with **`38.86×`** TTFT speedup `8.33 → 0.21 / 0.21 s`, and `28k` `long_context_retrieval` PASS at `27,849` tok in `26.6 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true` at `99.59%` cache reuse, `long_context_coherence` `unique_4gram_ratio: 1.0`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **GSM8K-250:** **243 / 250 (97.2%)**, `0` truncated, `0` errors (`mean 261.8` / `median 243.0` / `max 667` completion tokens) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` markup leaks, `0` truncated, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
- **MMLU-Pro-140:** **113 / 140 (80.7%)** (`113 / 129 = 87.6%` non-truncated), `11` truncated, `0` errors (`mean 1,047.0` / `median 649.5` tok; evaluated on the identical `5b8788d1` `IQ3_XXS` + `ngram-Q8_0` + `q8_0` KV checkpoint via `llama-server` alias `iq3xxs`, [bench/accuracy/method-mmlu-pro.json](bench/accuracy/method-mmlu-pro.json)) — **+10.0 pts** and **−28% fewer completion tokens** (with `4096`-token censoring) than `UD-IQ1_S` (`99/140`, `70.7%`, `24` truncated, `mean 1,453.0` tok, [iq1s artifact](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy/mmlu_pro.json)) and **+5.7 pts** ahead of `dondon Q2_K_S` (`105/140`, `75.0%`) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
