# LFM2.5-24B-A2B QAD-Q4_0 on llama.cpp, 16 GiB (2×32k)

Measured on one discrete NVIDIA GeForce RTX 4090 Laptop GPU (16 GiB VRAM) with `llama.cpp` `1.2.0-dev` (`b13560`). Plain `QAD-Q4_0` decoding is the default because at 4-bit (~1.2 GiB active weights per token across 2.45B active parameters, with 30 O(1) short-convolution layers and only 10 GQA layers), it beats the F16 DSpark drafter by **+20% to +100%** across 1k–24k context and **+45%** at `C2` while saving **1.65 GiB** of VRAM.

| | |
|---|---|
| Test hardware | 1x NVIDIA GeForce RTX 4090 Laptop GPU, compute capability 8.9, 16 GiB VRAM (`16,376 MiB`), x86_64 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev`, build `b13560` (`336d4593b`), CUDA 12.8 |
| Model | [`LiquidAI/LFM2.5-24B-A2B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) at `d790f111166905bfb36a81e12a403701ac23a1ca`, `LFM2.5-24B-A2B-QAD-Q4_0.gguf` (`12.65 GiB`, LFM Open License v1.0) |
| Optional drafter | [`LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF) at `9222226d8d0fea777a25988e7389e543e99e4e0d`, `LFM2.5-24B-A2B-DSpark-F16.gguf` (`0.62 GiB`, [deployment-dspark.yaml](deployment-dspark.yaml)) |
| Measured | 2026-12-21 |

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-lfm2.5-24b-a2b-qad-q4_0-16gib`) marked `outside_keystone`: deployment.yaml passes Keystone-reserved extra_args (--fit, --kv-unified) that Keystone renders from typed deployment fields; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-lfm2.5-24b-a2b-qad-q4_0-16gib
```

## Run it

```bash
keystone engine add /path/to/llama-server --name llamacpp
keystone deploy model --file llamacpp/lfm2.5-24b-a2b-qad-q4_0-16gib/deployment.yaml
keystone start deployment lfm25-24b-a2b-qad-q4_0-16gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"lfm25-24b-a2b-qad-q4_0-16gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

Note: `LFM2.5-24B-A2B` is a pure reasoning model whose chat template opens `<think>` automatically on every assistant turn. `--reasoning-format auto` splits thinking into `reasoning_content` without tag leaks.

## Measured performance

| Metric | Plain `QAD-Q4_0` (**default**) | `QAD-Q4_0 + DSpark-9` (companion) |
|---|---:|---:|
| Peak GPU VRAM | **13.91 GiB** (`2.1 GiB` headroom) | 15.57 GiB (`0.4 GiB` headroom) |
| Decode, `0.5k / 1k / 2k / 4k` | 183 / **178** / **180** / **179** tok/s | **202** / 146 / 140 / 154 tok/s |
| Decode, `8k / 16k / 24k` | **172** / **164** / **155** tok/s | 143 / 120 / 77.4 tok/s |
| TTFT, `0.5k / 2k / 8k / 16k / 24k` | **0.075 / 0.253 / 0.954 / 1.98 / 3.09 s** | 0.079 / 0.283 / 1.03 / 2.18 / 3.42 s |
| Concurrency `C1` (512 tok, 4 rounds) | **182.4 tok/s** agg (`184.9` per stream, `44 ms` TTFT p50) | 137.0 tok/s agg (`138.5` per stream, `48 ms` TTFT p50) |
| Concurrency `C2` (512 tok, 4 rounds) | **236.8 tok/s** agg (`119.9` per stream, `65 ms` TTFT p50) | 163.1 tok/s agg (`87.4` per stream, `109 ms` TTFT p50) |
| Prefix reuse (8k, 3 turns) | Unified KV (`--kv-unified`) | `1.06 s → 0.050 s` (**21×** TTFT speedup) |

Why plain beats `DSpark-F16` on `llama.cpp b13560`: `llama.cpp`'s `draft-dspark` currently runs without Markov context (`has_markov_context=false`), averaging **20.8–23.3%** draft acceptance on mixed prompts (though **56.1%** on math/code), and the F16 drafter's 5 full-attention layers grow linearly with context while 30/40 of the target's layers are O(1) short convolutions.

Full `shardiolabs-bench 0.3.1` report: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/charts/](bench/charts/) · [bench/summary/](bench/summary/) · [bench/results.json](bench/results.json) · [bench/results-dspark.json](bench/results-dspark.json).

![LFM2.5-24B-A2B QAD-Q4_0 on llama.cpp summary](bench/summary/summary-wide.png)

## Accuracy and serving contract

Measured directly against `llama-server` (`b13560`, `LFM2.5-24B-A2B-QAD-Q4_0.gguf`, `temperature: 0`, `max_tokens: 4096`):

- **Tools-30:** **30 / 30 (100.0%)** — `30` valid JSON, `30` right function, `30` required args present, `0` markup leaks, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json))
- **GSM8K-250:** **221 / 250 (88.4%)** — `25` length-truncated at 4096 tokens, `0` errors (`221/225 = 98.2%` on non-truncated responses) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json))
- **Serving contract ([bench/contract.json](bench/contract.json), `--thinking-off-mode always_on`):**
  - **Passed (5/6 core):** `thinking_on`, `thinking_off` (`always_on`), `tool_call` (`get_weather`), `json_schema`, `long_context_retrieval` (`24,361` tokens, exact `ORBIT-9481-COBALT`).
  - **Prefix cache note:** `99.64%` cached prompt tokens (`8,286 / 8,316`, **22.1×** TTFT speedup `1.056 s → 0.0478 s`); the automated turn-2 needle check reported false only because always-on `<think>` consumed the small default turn-2 token limit before closing `</think>`.

## License notice

`LiquidAI/LFM2.5-24B-A2B` and its derivative checkpoints are released under **LFM Open License v1.0** (royalty-free commercial use conditioned on the Legal Entity having under $10M annual revenue).
