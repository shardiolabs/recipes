# MiniMax-M3 IQ1_S + DSpark on llama.cpp 1.2.0-dev, 48 GiB MoE-cache (2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GiB` GDDR7, SM120a) under a **48 GiB VRAM cap** (`resources: {gpu: 43.5GiB, ram: 96GiB}`). Brings **428B-parameter MiniMax-M3** ([`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF), imatrix `IQ1_S`, `84.31 GiB`) plus the `2.05 GiB` **DSpark `k=7`** speculative drafter ([`Anbeeld/MiniMax-M3-DSpark-GGUF`](https://huggingface.co/Anbeeld/MiniMax-M3-DSpark-GGUF), `Q8_0`) onto **one 48 GiB discrete GPU** (L40S / RTX 6000 Ada / A6000 / RTX A6000) with **two 65,536-token `q8_0` KV slots** (`131,072` total KV) using dynamic GPU MoE LRU caching (`--load-mode none --cpu-moe --moe-cache-mib 20480 --moe-cache-cpu-share 0`, holding `20.0 GiB` of hot routed experts in VRAM alongside trunk, attention, KV cache, and DSpark drafter). Peaks at **42.67 GiB** sampled VRAM (`43,692 MiB` post-benchmark `nvidia-smi`; clears the default 8% managed reserve of `44.15 GiB` on `49,140 MiB` 48 GiB cards by `1.48 GiB`; `24 GiB` sibling with `3 GiB` GPU MoE-cache measured `77.58 GiB` `llama-server` host RSS under `--load-mode none`), delivering **24.5–32.8 tok/s** across **`0.5k–60k`** (`29.5` at `0.5k`, `32.8` at `2k`, `24.5` at `60k`; **18.6 tok/s** `C1` / **16.7 tok/s** `C2` aggregate median, up to **20.7 tok/s** `C2` round peak, DSpark **$\tau = 2.37\text{--}2.79$** — set `max_concurrent_requests: 1` for pure single-stream latency if two concurrent slots are not needed) and passing **6/6 core serving contract checks** (`99.76%` prefix cache hit, **30.54×** TTFT speedup, `26,661`-token retrieval PASS).

| | |
|---|---|
| Target hardware | Single 48 GiB discrete GPU (L40S / RTX 6000 Ada / RTX A6000) + 96 GiB host RAM (`resources: {gpu: 43.5GiB, ram: 96GiB}`) |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120a, 96 GiB GDDR7), 2× AMD EPYC 7642 48-Core, x86_64 |
| System | Ubuntu 24.04.1 LTS, NVIDIA driver 620.73.04, CUDA 12.8 (`sm_120a`) |
| Engine | Stock `llama.cpp 1.2.0-dev` (commit `e251ff1fd`, `-DGGML_CUDA=ON`) |
| Model | [`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF) at `2ee48e5fcf21a2522ee2fb9ffaa15592ec5498e6` (`MiniMax-M3-IQ1_S`, 3 shards, `84.31 GiB`) |
| Drafter | [`Anbeeld/MiniMax-M3-DSpark-GGUF`](https://huggingface.co/Anbeeld/MiniMax-M3-DSpark-GGUF) at `8e3fb88f7dade31b38d5639aa486f997132c409f` (`MiniMax-M3-DSpark-Q8_0.gguf`, `2.05 GiB`, `--spec-type draft-dspark --spec-draft-n-max 7`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--load-mode none --cpu-moe --moe-cache-mib 20480 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-minimax-m3-iq1s-48gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/minimax-m3-iq1s-48gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/minimax-m3-iq1s-48gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-minimax-m3-iq1s-48gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp \
  --approve-option=--load-mode \
  --approve-option=--cpu-moe \
  --approve-option=--moe-cache-mib \
  --approve-option=--moe-cache-cpu-share \
  --approve-option=--spec-type \
  --approve-option=--spec-draft-n-max \
  --approve-option=--spec-draft-ngl
keystone deploy model --file llamacpp/minimax-m3-iq1s-48gib/deployment.yaml --activate --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"minimax-m3-iq1s-48gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **29.5 / 32.8 / 31.7 / 29.4 / 24.7 / 24.5** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **262 / 333 / 358 / 334 / 346 / 297** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 1.86 / 6.08 / 22.8 / 47.9 / 87.2 / 205 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **18.6 / 16.7** tokens/s (up to **20.7** `C2` round peak) |
| Per-stream decode median (1 / 2 streams) | **19.5 / 8.69** tokens/s |
| DSpark draft acceptance / $\tau$ (1 / 2 streams) | **19.8% ($\tau=2.37$) / 25.8% ($\tau=2.79$)** |
| TTFT p50 (1 / 2 streams) | 1.45 / 2.17 s |
| Sampled GPU VRAM (`bench/results.json`, 3,121 samples) | `41.30 GiB` lowest / **42.67 GiB** peak (`43,692 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_none --retrieval-tokens 30000 --tool-probes --replay-probes`): **6/6 core contract checks PASS** and **4/9 probes PASS** (`stop_clipping` PASS and `3/5` tool probes PASS; `long_context_coherence` at 26.7k hits the 320-token probe budget inside reasoning tokens). Same `bartowski/MiniMax-M3-GGUF` `IQ1_S` + `Anbeeld/MiniMax-M3-DSpark-GGUF` `Q8_0` weights evaluated for accuracy on [`llamacpp/minimax-m3-iq1s-96gib`](../minimax-m3-iq1s-96gib/) (**Tools-30 30/30 = 100.0%**, **GSM8K-250 202/250 = 80.8%** raw / `94.8%` non-truncated).

| Manifest | Thinking on | Thinking off (`reasoning_effort: "none"`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Probes | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `reasoning_len=197`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.76%** cached tokens; `28.56 → 0.935 s`, **30.54×** speedup) | pass at 26,661 tokens (TTFT 105.7 s) | **4/9 pass** (`stop_clipping`, `3/5` tool probes) | [JSON](bench/contract/deployment.json) |
