# MiniMax-M3 IQ1_S on llama.cpp 1.2.0-dev, 24 GiB MoE-cache (1×64k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GiB` GDDR7, SM120a) under a **24 GiB VRAM cap** (`resources: {gpu: 20.5GiB, ram: 96GiB}`). Brings **428B-parameter MiniMax-M3** ([`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF), imatrix `IQ1_S`, `84.31 GiB`) onto **a single 24 GiB consumer or workstation GPU** (RTX 3090 / RTX 4090 / RTX PRO 4000 Blackwell 24GB) with a **65,536-token `q8_0` KV cache** using dynamic GPU MoE LRU caching (`--load-mode none --cpu-moe --moe-cache-mib 3072 --moe-cache-cpu-share 0`, keeping the full dense trunk, attention, and KV cache in VRAM alongside a `3.0 GiB` GPU LRU expert cache while streaming GGUF shards directly into destination buffers at **`77.58 GiB` measured `llama-server` host RSS**). Peaks at **18.20 GiB** sampled VRAM (`18,632 MiB` post-benchmark `nvidia-smi`; clears the default 8% managed reserve of `21.98 GiB` on `24,467 MiB` 24 GiB cards by `3.78 GiB`), sustaining a flat **12.9–11.8 tok/s** across **`0.5k–60k`** (**12.0 tok/s** `C1` aggregate median / **12.4 tok/s** per stream) and passing **6/6 core serving contract checks** (`99.68%` prefix cache hit, **8.68×** TTFT speedup, `26,661`-token retrieval PASS) plus **4/5 coding-agent tool probes**.

| | |
|---|---|
| Target hardware | Single 24 GiB discrete GPU (RTX 3090 / RTX 4090 / RTX PRO 4000 24GB) + 96 GiB host RAM (`resources: {gpu: 20.5GiB, ram: 96GiB}`) |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120a, 96 GiB GDDR7), 2× AMD EPYC 7642 48-Core, x86_64 |
| System | Ubuntu 24.04.1 LTS, NVIDIA driver 620.73.04, CUDA 12.8 (`sm_120a`) |
| Engine | Stock `llama.cpp 1.2.0-dev` (commit `e251ff1fd`, `-DGGML_CUDA=ON`) |
| Model | [`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF) at `2ee48e5fcf21a2522ee2fb9ffaa15592ec5498e6` (`MiniMax-M3-IQ1_S`, 3 shards, `84.31 GiB`) |
| Context & KV cache | `65,536` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--load-mode none --cpu-moe --moe-cache-mib 3072 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-minimax-m3-iq1s-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/minimax-m3-iq1s-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/minimax-m3-iq1s-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-minimax-m3-iq1s-24gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp \
  --approve-option=--load-mode \
  --approve-option=--cpu-moe \
  --approve-option=--moe-cache-mib \
  --approve-option=--moe-cache-cpu-share
keystone deploy model --file llamacpp/minimax-m3-iq1s-24gib/deployment.yaml --activate --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"minimax-m3-iq1s-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **12.9 / 12.4 / 12.6 / 12.6 / 12.1 / 11.8** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **221 / 264 / 281 / 286 / 285 / 258** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 2.19 / 7.77 / 28.4 / 55.9 / 106 / 236 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **12.0** tokens/s (up to **12.1** round peak) |
| Per-stream decode median (1 stream) | **12.4** tokens/s |
| TTFT p50 (1 stream) | 1.43 s |
| Sampled GPU VRAM (`bench/results.json`, 3,408 samples) | `18.19 GiB` lowest / **18.20 GiB** peak (`18,632 MiB` post-benchmark `nvidia-smi`) |
| Measured `llama-server` host RSS ([bench/ps-llama-server.txt](bench/ps-llama-server.txt)) | **77.58 GiB** (`81,349,324 KiB`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_none --retrieval-tokens 30000 --tool-probes --replay-probes`): **6/6 core contract checks PASS** and **5/9 probes PASS** (`stop_clipping` PASS and **`4/5` tool probes PASS** including `tool_multiturn_roundtrip`; `long_context_coherence` at 26.7k retrieves `NOVA-3817-AMBER` with `unique_4gram_ratio: 1.0` and `35` visible summary words before hitting the 320-token probe budget). Same `bartowski/MiniMax-M3-GGUF` `IQ1_S` weights evaluated for accuracy on [`llamacpp/minimax-m3-iq1s-96gib`](../minimax-m3-iq1s-96gib/) (**Tools-30 30/30 = 100.0%**, **GSM8K-250 202/250 = 80.8%** raw / `94.8%` non-truncated).

| Manifest | Thinking on | Thinking off (`reasoning_effort: "none"`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Probes | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `reasoning_len=72`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.68%** cached tokens; `37.48 → 4.32 s`, **8.68×** speedup) | pass at 26,661 tokens (TTFT 137.4 s) | **5/9 pass** (`stop_clipping`, `4/5` tool probes) | [JSON](bench/contract/deployment.json) |
