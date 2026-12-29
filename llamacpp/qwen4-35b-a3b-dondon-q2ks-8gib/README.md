# Qwen4-35B-A3B dondon Q2_K_S on llama.cpp, 8 GiB (1×32k, 20 GiB RAM)

Measured through published Keystone `0.6.0` on a 16 GB NVIDIA GeForce RTX 4090 Laptop GPU with **8,186 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **7,455 MiB (7.28 GiB)** of free physical VRAM before launch. Decode speed reflects this laptop's GPU and host-memory bandwidth rather than a specific physical 8 GB card's; the memory cap enforces the 8 GiB discrete VRAM fit with ~1 GiB headroom for display/OS overhead.

Lower-RAM, faster-decode companion to [qwen4-35b-a3b-gsq-iq3xxs-8gib](../qwen4-35b-a3b-gsq-iq3xxs-8gib/): uses [`kaitchup/Qwen4-35B-A3B-dondon-GGUF`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) **`Q2_K_S`** (`23.70 GiB` total across two standard split-PLE shards; rated in the BF16 tier at `72.4` vs. `73.2` BF16 / `1.24×` tokens in [Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)) with `--cpu-moe --moe-cache-mib 4096`. Fits inside **`6.90 GiB` peak VRAM** (`7,062 MiB` — less VRAM than `UD-IQ1_S` `6.99 GiB`) and **`20 GiB` reserved host RAM**, sustains **`93.8 / 92.7 / 92.2 / 93.3 / 91.9 tok/s`** flat across `0.5k–30k` context (`81.2 tok/s` C1 aggregate / `86.3 tok/s` per stream), and passes **6/6 serving contract** + **3/4 probes**.

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (`8,186 MiB` pinned externally → `7.28 GiB` free VRAM before launch), `61 GiB` RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver 620.70.10, CUDA 13.5 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `5c9cd37`, `-DGGML_CUDA=ON`) |
| Model | [`kaitchup/Qwen4-35B-A3B-dondon-GGUF`](https://huggingface.co/kaitchup/Qwen4-35B-A3B-dondon-GGUF) at `c0e7b2d852e277dea59663d4234e32fd4415c8aa` (`Q2_K_S`: two shards, `23.70 GiB` total — `12.97 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU,token_embd.weight=CPU --cpu-moe --moe-cache-mib 4096 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 7GiB, ram: 20GiB}`) |
| Measured | 2026-12-25 (`shardiolabs-bench 0.3.2`, `--replay-probes` contract) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-dondon-q2ks-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-dondon-q2ks-8gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-dondon-q2ks-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-dondon-q2ks-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (under 7.28 GiB free-VRAM cap)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **93.8 / 92.7 / 92.2 / 93.3 / 91.9** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 978 / 1,300 / 1,513 / 1,491 / 1,477 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.524 / 1.55 / 5.27 / 10.7 / 20.5 s |
| Concurrency C1 (`512` tok, 3 rounds, `prompts-workloads.json`) | **81.2** tok/s aggregate (**86.3** tok/s per stream, TTFT p50 `0.351 s`, p95 `0.379 s`) |
| Peak GPU VRAM (`llama-server`) | **6.90 GiB** (`7,062 MiB` under the `7.28 GiB` cap and `7 GiB` GPU reservation) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked 2026-12-25 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.76%` cached with **`27.61×`** TTFT speedup `7.72 → 0.28 / 0.22 s`, and `28k` `long_context_retrieval` PASS at `27,849` tok in `24.0 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true` at `99.59%` cache reuse, `long_context_coherence` `unique_4gram_ratio: 1.0`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **Accuracy:** Serves the identical `dondon Q2_K_S` (`c0e7b2d8`) checkpoint and `q8_0` KV cache evaluated via `llama-server` alias `dondon-q2ks` ([12 GiB accuracy artifacts](../qwen4-35b-a3b-dondon-q2ks-12gib/bench/accuracy/)): **243 / 250 (97.2%) GSM8K**, **29 / 30 (96.7%) Tools**, and **105 / 140 (75.0%) MMLU-Pro-140** (`105/123 = 85.4%` non-truncated, `mean 1,238.3` tok). For higher hard-task accuracy (`113/140`, `80.7%`) on hosts with `28 GiB` RAM, see [qwen4-35b-a3b-gsq-iq3xxs-8gib](../qwen4-35b-a3b-gsq-iq3xxs-8gib/).
