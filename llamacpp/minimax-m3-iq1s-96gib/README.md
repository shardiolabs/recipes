# MiniMax-M3 IQ1_S + DSpark on llama.cpp 1.2.0-dev, 96 GiB MoE-cache (2×64k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GiB` GDDR7, SM120a). Brings **428B-parameter MiniMax-M3** ([`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF), imatrix `IQ1_S`, `84.31 GiB`) plus the `2.05 GiB` **DSpark `k=7`** speculative drafter ([`Anbeeld/MiniMax-M3-DSpark-GGUF`](https://huggingface.co/Anbeeld/MiniMax-M3-DSpark-GGUF), `Q8_0`) onto **one 96 GiB discrete GPU** with **two 65,536-token `q8_0` KV slots** (`131,072` total KV) using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 64512 --moe-cache-cpu-share 0`, holding `63.0 GiB` of hot routed experts — ~88% of all experts in the 428B model — directly in VRAM). Peaks at **85.51 GiB** sampled VRAM (`87,558 MiB` post-benchmark `nvidia-smi` of `97,887 MiB`; clears the default 8% managed reserve of `87.94 GiB` by `>2.4 GiB`), delivering **77.4–44.2 tok/s** across **`0.5k–60k`** (**59.3 tok/s** `C2` aggregate median, up to **66.4 tok/s** `C2` peak, DSpark **$\tau = 2.37\text{--}2.71$**) while passing **6/6 core serving contract checks** (`99.76%` prefix cache hit, **54.98×** TTFT speedup, `49.6k` retrieval and coherence PASS) and **Tools-30 30/30 (100.0%)**.

| | |
|---|---|
| Target hardware | Single 96 GiB discrete GPU (RTX PRO 6000 96GB / H200 / B200) + 96 GiB host RAM (`resources: {gpu: 86.5GiB, ram: 96GiB}`) |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120a, 96 GiB GDDR7), 2× AMD EPYC 7642 48-Core, x86_64 |
| System | Ubuntu 24.04.1 LTS, NVIDIA driver 620.73.04, CUDA 12.8 (`sm_120a`) |
| Engine | Stock `llama.cpp 1.2.0-dev` (commit `e251ff1fd`, `-DGGML_CUDA=ON`) |
| Model | [`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF) at `2ee48e5fcf21a2522ee2fb9ffaa15592ec5498e6` (`MiniMax-M3-IQ1_S`, 3 shards, `84.31 GiB`) |
| Drafter | [`Anbeeld/MiniMax-M3-DSpark-GGUF`](https://huggingface.co/Anbeeld/MiniMax-M3-DSpark-GGUF) at `8e3fb88f7dade31b38d5639aa486f997132c409f` (`MiniMax-M3-DSpark-Q8_0.gguf`, `2.05 GiB`, `--spec-type draft-dspark --spec-draft-n-max 7`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 64512 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-minimax-m3-iq1s-96gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/minimax-m3-iq1s-96gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/minimax-m3-iq1s-96gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-minimax-m3-iq1s-96gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp \
  --approve-option=--cpu-moe \
  --approve-option=--moe-cache-mib \
  --approve-option=--moe-cache-cpu-share \
  --approve-option=--spec-type \
  --approve-option=--spec-draft-n-max \
  --approve-option=--spec-draft-ngl
keystone deploy model --file llamacpp/minimax-m3-iq1s-96gib/deployment.yaml --activate --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"minimax-m3-iq1s-96gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **77.4 / 77.3 / 70.8 / 67.1 / 54.3 / 44.2** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **697 / 790 / 815 / 759 / 633 / 466** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 0.701 / 2.56 / 9.98 / 21.1 / 47.6 / 130 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **39.7 / 59.3** tokens/s (up to **66.4** `C2` round peak) |
| Per-stream decode median (1 / 2 streams) | **41.8 / 33.5** tokens/s |
| DSpark draft acceptance / $\tau$ (1 / 2 streams) | **19.8% ($\tau=2.37$) / 24.7% ($\tau=2.71$)** |
| TTFT p50 (1 / 2 streams) | 0.654 / 0.841 s |
| Sampled GPU VRAM (`bench/results.json`, 1,620 samples) | `84.89 GiB` lowest / **85.51 GiB** peak (`87,558 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_none --retrieval-tokens 56000 --tool-probes --replay-probes`): **6/6 core contract checks PASS** and **5/9 probes PASS** (`stop_clipping` PASS, `3/5` tool probes PASS, and `49,647`-token `long_context_coherence` PASS with `unique_4gram_ratio: 1.0`).

| Manifest | Thinking on | Thinking off (`reasoning_effort: "none"`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Probes | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `reasoning_len=217`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.76%** cached tokens; `13.53 → 0.246 s`, **54.98×** speedup) | pass at 49,621 tokens (TTFT 114.7 s) | **5/9 pass** (`stop_clipping`, `49.6k` coherence) | [JSON](bench/contract/deployment.json) |

## Accuracy

Evaluated 2026-12-26 through Keystone 0.6.0 with [eval_accuracy.py](../../tools/chat-accuracy/) (`--concurrency 2 --max-tokens 4096 --temperature 0`):

| Suite | Score | Details | Raw |
|---|---|---|---|
| **Tools-30** | **30 / 30 (100.0%)** | 30/30 valid JSON & right function, 0 truncations, 0 markup leaks | [tools.json](bench/accuracy/tools.json) |
| **GSM8K-250** | **202 / 250 (80.8%)** | 37 length truncations at 4,096 tok (`202/213 = 94.8%` non-truncated), 0 HTTP errors | [gsm8k.json](bench/accuracy/gsm8k.json) |
| **MMLU-Pro-140** | **65 / 140 (46.4%)** | 63 length truncations at 4,096 tok (`65/77 = 84.4%` non-truncated), 0 HTTP errors | [mmlu_pro.json](bench/accuracy/mmlu_pro.json) |
