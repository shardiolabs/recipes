# Qwen4-35B-A3B GSQ-RCO IQ2_S + MTP2 on llama.cpp, 12 GiB (1×32k)

Measured through published Keystone `0.6.0` on a physical **12 GB NVIDIA GeForce RTX 3060** using stock `llama.cpp` `1.2.0-dev` (`d5805a3`) with dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 7168 --moe-cache-cpu-share 0`), native `ple_file` (`--ple` + `--lazy-mode on`), and embedded MTP (`n=2`).

Upgrades the 12 GiB tier over `UD-IQ1_S` (`qwen4-35b-a3b-iq1s-12gib`) with ISTA-DASLab's **`GSQ-RCO IQ2_S`** (`12.47 GiB` backbone + `20.27 GiB` `Q8_0` PLE streamed lazily from NVMe): fits in **`9.83 GiB` peak VRAM**, decodes at **`76.9 / 64.6 / 69.5 / 70.1 / 70.1 tok/s`** across `0.5k–30k` context (`60.5 tok/s` C1 aggregate / `64.7 tok/s` per stream, `58.6%` MTP2 draft acceptance, $\tau = 2.16$), passes **6/6 serving contract** (`3/4` probes including branched prefix replay and long-context coherence), and matches the 16 GiB `Q3_K_XXS` quality tier with **243/250 (97.2%) GSM8K** and **29/30 (96.7%) Tools** (`0` truncated, `0` errors).

> **Higher-accuracy 12 GiB successors:** Keep this recipe as the physical RTX 3060 12 GB measurement with MTP `n=2`. In independent 5-benchmark testing ([Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)), `GSQ-RCO IQ2_S` drops to `67.6` (`1.26×` tokens) vs. `73.2` BF16; for BF16-level accuracy (`73.8`, `80.7%` MMLU-Pro-140) with `26 GiB` RAM prefer [llamacpp/qwen4-35b-a3b-gsq-iq3xxs-12gib](../qwen4-35b-a3b-gsq-iq3xxs-12gib/), or for `16 GiB` RAM hosts prefer [llamacpp/qwen4-35b-a3b-dondon-q2ks-12gib](../qwen4-35b-a3b-dondon-q2ks-12gib/) (`72.4` Kaitchup, `75.0%` MMLU-Pro-140).

| | |
|---|---|
| Hardware | 1× NVIDIA GeForce RTX 3060 12 GB (SM86), x86_64 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121` (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` `12.47 GiB` + `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` `20.27 GiB` PLE) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| Placement & spec | `--override-tensor per_layer_token_embd.weight=CPU --lazy-mode on --cpu-moe --moe-cache-mib 7168 --moe-cache-cpu-share 0 --spec-type draft-mtp --spec-draft-n-max 2` |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 11008MiB, ram: 28GiB}`) |
| Measured | 2026-12-24 (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-gsq-iq2s-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-gsq-iq2s-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-gsq-iq2s-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-gsq-iq2s-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-gsq-iq2s-12gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-gsq-iq2s-12gib-mtp2 --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-gsq-iq2s-12gib-mtp2","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (RTX 3060 12 GB)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **76.9 / 64.6 / 69.5 / 70.1 / 70.1** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 623 / 817 / 911 / 910 / 894 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.821 / 2.47 / 8.78 / 17.7 / 33.7 s |
| Concurrency C1 (512 tok, 5 rounds) | **60.5** tok/s aggregate (**64.7** tok/s per stream, TTFT p50 `0.525 s`, p95 `0.579 s`) |
| Speculative decoding (MTP `n=2`) | **58.6%** draft acceptance, $\tau = \mathbf{2.16}$ tok/verify |
| Peak GPU VRAM (`nvidia-smi`) | **9.83 GiB** (`10,065 MiB` across context, concurrency, and accuracy) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Prompt processing speed](bench/charts/context-prompt_tps.png)

## Serving contract & accuracy

Checked 2026-12-24 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off`, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.76%` cached with **`37.01×`** TTFT speedup `11.00 → 0.30 s`, and `28k` `long_context_retrieval` PASS in `35.3 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay`, `long_context_coherence`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **GSM8K-250:** **243 / 250 (97.2%)**, `0` truncated, `0` errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` markup leaks, `0` truncated, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
