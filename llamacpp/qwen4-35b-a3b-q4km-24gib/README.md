# Qwen4-35B-A3B ggml-org Q4_K_M on llama.cpp, 24 GiB (4×32k C4)

Measured through published Keystone `0.6.0` on a physical **24 GB NVIDIA GeForce RTX 3090** (`SM86`) using stock `llama.cpp` `1.2.0-dev` (`0376b39`).

Upgrades the 24 GiB tier over `UD-IQ4_XS` ([qwen4-35b-a3b-iq4xs-24gib](../qwen4-35b-a3b-iq4xs-24gib/)) to **`ggml-org/Qwen4-35B-A3B-GGUF` `Q4_K_M`** (`30.64 GiB` across 3 shards — language model weights all on GPU, PLE n-gram table on CPU under llama.cpp's default `--lazy-mode auto`). Fits cleanly in **`22.14 GiB` peak VRAM** (`22,668 MiB`) with **4 concurrent 32k slots**, decodes at **`111 / 109 / 106 / 105 / 104 tok/s`** flat across `0.5k–30k` context (`3,258 tok/s` prefill at 16k), scales to **`223 tok/s` aggregate at C4** (`61.6 tok/s` per stream), passes **6/6 serving contract** (`thinking_off` `19*21=399`, `99.76%` prefix cache, `28k` retrieval) + **3/4 probes** (branched prefix replay and 28k coherence), and scores **115/140 (82.1%) MMLU-Pro-140** (`115/127 = 90.6%` non-truncated), **244/250 (97.6%) GSM8K**, and **29/30 (96.7%) Tools**.

> **Why `ggml-org Q4_K_M` on 24 GiB?** In independent 5-benchmark evaluations ([Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)), `ggml-org Q4_K_M` ranked #1 of all 27 tested checkpoints (`74.2` vs. `73.2` BF16 at `1.02×` tokens — `+3.9` pts above `UD-IQ4_XS` `70.3`). On our own pinned `MMLU-Pro-140` + `GSM8K-250` suite, it scores `115/140` (`82.1%`; `90.6%` non-truncated) — statistically tied with `GSQ-RCO IQ3_XXS` (`113/140`, `80.7%`) within `n=140` noise and ahead of `dondon Q2_K_S` (`105/140`, `75.0%`) and `UD-IQ1_S` (`99/140`, `70.7%`, [iq1s artifact](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy/mmlu_pro.json)) — while keeping all LM weights on GPU with 4 concurrent 32k slots.

| | |
|---|---|
| Hardware | 1× NVIDIA GeForce RTX 3090 24 GB (`24,576 MiB`, SM86), x86_64 |
| System | Ubuntu 24.04, NVIDIA driver `610.57.04`, CUDA `13.2` |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `0376b39`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) at `3491e7cd686ae33d406931faf76db98fc6cb9c06` (`Q4_K_M`: 3 shards, `30.64 GiB` total) |
| Context & KV | `4×32,768` tokens (`131,072` total), `q8_0` KV cache, `--flash-attn on` |
| Placement | `--override-tensor per_layer_token_embd.weight=CPU` (all LM weights + KV on GPU, PLE on CPU) |
| Keystone | `0.6.0`, `keystone start standalone` (`resources: {gpu: 22.5GiB, ram: 16GiB}`) |
| Measured | 2026-12-25 (`shardiolabs-bench 0.3.2`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30` + `MMLU-Pro-140`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-q4km-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-q4km-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-q4km-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-q4km-24gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-q4km-24gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-q4km-24gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-q4km-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (RTX 3090 24 GB)

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **111 / 109 / 106 / 105 / 104** tokens/s |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | **1,528 / 2,626 / 3,239 / 3,258 / 3,081** tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.323 / 0.778 / 2.47 / 4.90 / 9.80 s |
| Concurrency `C1 / C2 / C4` (`512` tok, 3 rounds, `prompts-workloads.json`) | **103 / 160 / 223** tok/s aggregate (**108 / 85.1 / 61.6** tok/s per stream; TTFT p50 `0.211 / 0.382 / 0.853 s`) |
| Peak GPU VRAM (`nvidia-smi` whole-card) | **22.14 GiB** (`22,668 MiB`; idle `22,638 MiB` on `24,576 MiB` RTX 3090) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract & accuracy

Checked 2026-12-25 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) and [eval_accuracy.py](../../tools/chat-accuracy/) (`temperature: 0`, `max_tokens: 4096`, `concurrency: 4`):

- **Serving contract:** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.71% / 99.76%` cached with **`12.81×`** TTFT speedup `2.58 → 0.20 / 0.27 s`, and `28k` `long_context_retrieval` PASS at `27,849` tok in `9.3 s`) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true` at `99.59%` cache reuse, `long_context_coherence` `unique_4gram_ratio: 1.0`; `prestream_error_survival` fails as expected on `llama-server` clamping negative temperature). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **MMLU-Pro-140:** **115 / 140 (82.1%)** (`115 / 127 = 90.6%` non-truncated), `13` truncated, `0` errors (`mean 1,132.1` / `median 641.0` tok; `10/10` economics & health, `9/10` biology/business/law/math/other) ([bench/accuracy/mmlu_pro.json](bench/accuracy/mmlu_pro.json)).
- **GSM8K-250:** **244 / 250 (97.6%)**, `0` truncated, `0` errors (`mean 271.4` / `median 243.5` tok) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29 / 30 (96.7%)**, `0` markup leaks, `0` truncated, `0` errors (`mean 90.2` tok) ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
