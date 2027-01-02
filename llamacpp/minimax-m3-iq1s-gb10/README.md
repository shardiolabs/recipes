# MiniMax-M3 IQ1_S + DSpark on llama.cpp 1.2.0-dev, 1× GB10 128 GiB Unified (2×64k)

Measured through Keystone 0.6.0 on a single 128 GiB NVIDIA GB10 unified-memory system (`aarch64`, SM121 Blackwell). Brings **428B-parameter MiniMax-M3** ([`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF), imatrix `IQ1_S`, `84.31 GiB`) plus the `2.05 GiB` **DSpark `k=7`** speculative drafter ([`Anbeeld/MiniMax-M3-DSpark-GGUF`](https://huggingface.co/Anbeeld/MiniMax-M3-DSpark-GGUF), `Q8_0`) **100% GPU-resident** onto one 128 GiB GB10 box with **two 65,536-token `q8_0` KV slots** (`131,072` total KV). Peaks at **111.38 GiB** sampled unified memory (`113,983 MiB` `total - available` in `free-postbench.txt`; `resources: {gpu: 104GiB, ram: 8GiB}` = `112 GiB` unified reservation), delivering **20.0–8.49 tok/s** across **`0.5k–60k`** (**21.5 tok/s** `C2` aggregate median, up to **28.8 tok/s** `C2` round peak, DSpark **$\tau = 2.33\text{--}2.85$**) while passing **6/6 core serving contract checks** (`reasoning_effort: "none"` disables `<mm:think>` reasoning cleanly; **99.68%** prefix cache hit with **51.35×** TTFT speedup; **26.7k** retrieval and coherence PASS).

| | |
|---|---|
| Target hardware | 1× NVIDIA GB10 (`128 GiB` unified memory; requires `managed_limit >= 112GiB`, `free_reserve: 8GiB`) |
| Measured on | 1× NVIDIA GB10 (SM121 Blackwell, 128 GiB LPDDR5x unified), 20-core ARM Grace (`10× Cortex-X925 + 10× Cortex-A725`), `aarch64` |
| System | Ubuntu 24.04.1 LTS, NVIDIA driver 580.178.04, CUDA 13.0 (`sm_121a`) |
| Engine | Stock `llama.cpp 1.2.0-dev` (commit `e251ff1fd`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real`) |
| Model | [`bartowski/MiniMax-M3-GGUF`](https://huggingface.co/bartowski/MiniMax-M3-GGUF) at `2ee48e5fcf21a2522ee2fb9ffaa15592ec5498e6` (`MiniMax-M3-IQ1_S`, 3 shards, `84.31 GiB`) |
| Drafter | [`Anbeeld/MiniMax-M3-DSpark-GGUF`](https://huggingface.co/Anbeeld/MiniMax-M3-DSpark-GGUF) at `8e3fb88f7dade31b38d5639aa486f997132c409f` (`MiniMax-M3-DSpark-Q8_0.gguf`, `2.05 GiB`, `--spec-type draft-dspark --spec-draft-n-max 7`) |
| Context & KV cache | `65,536` tokens/slot × `2` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on`, all layers on GPU |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-minimax-m3-iq1s-gb10`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/minimax-m3-iq1s-gb10
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/minimax-m3-iq1s-gb10/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-minimax-m3-iq1s-gb10
```

## Compatibility and sizing notes

- **CUDA 13.0+ `sm_121a` build on GB10:** `llama.cpp`'s `ggml-cuda` CMake rewrites `12X` targets to architecture-specific `12Xa` (`sm_120a` will not run on SM 12.1 GB10). Build `llama-server` with CUDA 13.0+ targeting `-DCMAKE_CUDA_ARCHITECTURES="121a-real"`.
- **Unified memory policy and 2-slot long-context bound:** Keystone defaults to a 50% `system.managed_limit` on Linux unified-memory hosts unless configured. Set `managed_limit: 112GiB` and `free_reserve: 8GiB` under `host.resource_policy.memory.system` in your Keystone host/standalone config. Note that `llama.cpp` faults KV pages lazily on unified memory (`~0.12 GiB/1k` tokens): the `111.38 GiB` peak was measured with one slot filled to `60k` plus short (`~217`-token) `C2` prompts. If you serve two simultaneous `>32k` long-context streams on a 128 GiB GB10, lower `context_length` to `32768` (`2×32k`) or `max_concurrent_requests` to `1` (`1×64k`) to stay inside `112 GiB`.

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp \
  --approve-option=--spec-type \
  --approve-option=--spec-draft-n-max \
  --approve-option=--spec-draft-ngl
keystone deploy model --file llamacpp/minimax-m3-iq1s-gb10/deployment.yaml --activate --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"minimax-m3-iq1s-gb10","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens). Unified memory is sampled every 0.5 s via `free -b` (`total - available`).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **20.0 / 17.8 / 16.9 / 15.6 / 14.2 / 8.49** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **395 / 396 / 320 / 282 / 217 / 162** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 1.25 / 5.06 / 25.5 / 56.8 / 139 / 373 s |
| Concurrency aggregate median (1 / 2 streams, 3 rounds, 512 tok) | **12.3 / 21.5** tokens/s (up to **28.8** `C2` round peak) |
| Per-stream decode median (1 / 2 streams) | **12.4 / 11.0** tokens/s |
| DSpark draft acceptance / $\tau$ (1 / 2 streams) | **19.2% ($\tau=2.33$) / 26.8% ($\tau=2.85$)** |
| TTFT p50 (1 / 2 streams) | 0.644 / 1.04 s |
| Sampled unified memory (`bench/results.json`, 4,846 samples) | `103.25 GiB` lowest / **111.38 GiB** peak (`113,983 MiB` post-benchmark `total - available`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_none --retrieval-tokens 30000 --tool-probes --replay-probes`): **6/6 core contract checks PASS** and **5/9 probes PASS** (`4/5` tool probes + `26,687`-token `long_context_coherence` PASS with `unique_4gram_ratio: 1.0`).

| Manifest | Thinking on | Thinking off (`reasoning_effort: "none"`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Probes | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `reasoning_len=215`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.68%** cached tokens; `23.11 → 0.45 s`, **51.35×** speedup) | pass at 26,661 tokens (TTFT 109.0 s) | **5/9 pass** (`4/5` tool, `26.7k` coherence) | [JSON](bench/contract/deployment.json) |

## Accuracy

Serves the identical pinned `MiniMax-M3-IQ1_S` + `MiniMax-M3-DSpark-Q8_0` checkpoints (`bartowski/MiniMax-M3-GGUF` @ `2ee48e5fcf21a2522ee2fb9ffaa15592ec5498e6` + `Anbeeld/MiniMax-M3-DSpark-GGUF` @ `8e3fb88f7dade31b38d5639aa486f997132c409f`) evaluated in [llamacpp/minimax-m3-iq1s-96gib](../minimax-m3-iq1s-96gib/): **Tools-30 30/30 (100.0%, 0 markup leaks)** and **GSM8K-250 202/250 (80.8% raw; 202/213 = 94.8% non-truncated)**.

## Single-slot `1×64k` companion ([`deployment-1x64k.yaml`](deployment-1x64k.yaml))

For 128 GiB GB10 hosts with a tighter unified memory cap (`managed_limit >= 104GiB`, avoiding the 2-slot long-context ceiling), [`deployment-1x64k.yaml`](deployment-1x64k.yaml) runs the identical `MiniMax-M3-IQ1_S` + `DSpark-Q8_0` (`k=7`) stack with **`1` slot × `65,536` `q8_0` KV**.

Measured 2026-12-28 through **Keystone `0.6.0`** on `1× NVIDIA GB10` (`llama.cpp 1.2.0-dev+e251ff1fd`):

| Metric | `deployment-1x64k.yaml` (`1×64k`) |
|---|---|
| Decode median (`0.5k / 2k / 8k / 16k / 30k / 60k`) | **19.9 / 18.3 / 17.5 / 17.0 / 13.3 / 9.57** tokens/s |
| Prompt processing median (`0.5k / 2k / 8k / 16k / 30k / 60k`) | **412 / 412 / 381 / 340 / 283 / 206** tokens/s (**296 s** @ 60k) |
| `C1` concurrency median (5 rounds, 512 tok) | **18.1 tok/s** aggregate / **18.4 tok/s** per stream (up to **21.6 tok/s**, **$\tau=2.67$**, `TTFT p50 0.560 s`) |
| Memory (`llama-server` RSS / total-available peak) | **`94.41 GiB` idle / `99.88 GiB` post-bench RSS** · `100.65 GiB` min / **`104.50 GiB`** peak sampled (`107,041 MiB` post-bench `total - available`) |
| Serving contract ([`bench-1x64k/contract/deployment.json`](bench-1x64k/contract/deployment.json)) | **6/6 core PASS** (`391` thinking on, `399` `reasoning_effort: "none"`, tool call, JSON schema, **99.68%** prefix cache / **49.07×** TTFT speedup, `23.1k` retrieval PASS) · **5/9 probes PASS** (`stop_clipping` + `4/5` tool probes) |

Full `shardiolabs-bench 0.3.2` output: [bench-1x64k/summary.md](bench-1x64k/summary.md) · [bench-1x64k/report.html](bench-1x64k/report.html) · [bench-1x64k/data.csv](bench-1x64k/data.csv) · [bench-1x64k/results.json](bench-1x64k/results.json).
