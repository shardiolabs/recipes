# Qwen4-35B-A3B GSQ-RCO IQ3_XXS on llama.cpp, 8 GiB (1×32k)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **8,186 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **7,455 MiB (7.28 GiB)** of free physical VRAM before launch. Decode speed reflects this laptop's GPU and host-memory bandwidth rather than a specific physical 8 GB card's; the memory cap enforces the 8 GiB discrete VRAM fit with ~1 GiB headroom for display/OS overhead.

Upgrades the 8 GiB tier from `UD-IQ1_S` (`qwen4-35b-a3b-iq1s-8gib`) to **BF16-level accuracy** in **less VRAM** (**`6.96 GiB`** vs. `6.99 GiB`): ISTA-DASLab's 3.25 bpw **`GSQ-RCO IQ3_XXS`** (`14.47 GiB` backbone + `20.27 GiB` `Q8_0` PLE streamed lazily via `--lazy-mode on`) paired with stock `llama.cpp`'s dynamic GPU MoE LRU cache (`--cpu-moe --moe-cache-mib 4224 --moe-cache-cpu-share 0`) sustains **`86.3 / 85.8 / 84.9 / 78.7 / 81.8 tok/s`** across `0.5k–30k` context (`72.4 tok/s` C1 aggregate / `77.2 tok/s` per stream) and passes **6/6 serving contract** (`thinking_off` `19*21=399`, `99.76%` prefix cache, `28k` retrieval) + **3/4 probes** (branched prefix replay and 28k coherence).

> **Why `GSQ-RCO IQ3_XXS` over `UD-IQ1_S` on 8 GiB?** Independent 5-benchmark evaluations across coding, science, and long-horizon agentic tasks ([Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)) show `GSQ-RCO IQ3_XXS` matching BF16 (`73.8` vs. `73.2`, `1.07×` tokens), while `UD-IQ1_S` collapses to `52.4` and generates `2.31×` as many thinking tokens — making `IQ3_XXS` both far more accurate and **faster wall-clock to answer** on reasoning/agentic tasks despite the lower raw token rate. Requires `28 GiB` reserved host RAM (`--lazy-mode on` streams the 20.27 GiB PLE table on demand); for `20 GiB` RAM hosts see [qwen4-35b-a3b-dondon-q2ks-8gib](../qwen4-35b-a3b-dondon-q2ks-8gib/), and for 8-stream concurrency see [qwen4-35b-a3b-iq1s-8gib-8x16k](../qwen4-35b-a3b-iq1s-8gib-8x16k/).

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`8,186 MiB` pinned externally → `7.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver 620.70.10, CUDA 13.5 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `5c9cd37`, `-DGGML_CUDA=ON`) |
| Model | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` `14.47 GiB` + `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` `20.27 GiB` PLE) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU --lazy-mode on --cpu-moe --moe-cache-mib 4224 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 7GiB, ram: 28GiB}`) |
| Measured | 2026-12-25 (`shardiolabs-bench 0.3.2`, `--replay-probes` contract) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-gsq-iq3xxs-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-gsq-iq3xxs-8gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-gsq-iq3xxs-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-gsq-iq3xxs-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (under 7.28 GiB free-VRAM cap)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **86.3 / 85.8 / 84.9 / 78.7 / 81.8** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 746 / 1,029 / 1,214 / 960 / 1,052 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.682 / 1.98 / 6.61 / 16.9 / 28.7 s |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **72.4** tok/s aggregate (**77.2** tok/s per stream, TTFT p50 `0.431 s`, p95 `0.444 s`) |
| Peak GPU VRAM (`llama-server`) | **6.96 GiB** (`7,124 MiB` under the `7.28 GiB` cap and `7 GiB` GPU reservation) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked 2026-12-25 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.76%` cached with **`20.34×`** TTFT speedup `9.91 → 0.49 / 0.36 s`, and `28k` `long_context_retrieval` PASS at `27,849` tok in `30.5 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true` at `99.59%` cache reuse, `long_context_coherence` `unique_4gram_ratio: 1.0`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **Accuracy:** Serves the identical `GSQ-RCO IQ3_XXS` (`5b8788d1`) checkpoint, `ngram-Q8_0.gguf` PLE, and `q8_0` KV cache evaluated on the 12 GiB tier: **243 / 250 (97.2%) GSM8K** (`0` truncated, `mean 261.8` / `max 667` tok), **29 / 30 (96.7%) Tools**, and **113 / 140 (80.7%) MMLU-Pro-140** (`113/129 = 87.6%` non-truncated; `+10.0 pts` vs. `UD-IQ1_S` `99/140`, [iq1s artifact](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy/mmlu_pro.json)) ([12 GiB accuracy artifacts](../qwen4-35b-a3b-gsq-iq3xxs-12gib/bench/accuracy/)).
