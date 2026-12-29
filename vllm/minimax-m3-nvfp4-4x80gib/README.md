# MiniMax-M3 NVFP4 on stock vLLM 0.35.0 (4× 80+ GiB GPUs, TP=4, zero remote code)

Measured through Keystone 0.6.0 on 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`TP=4, PP=1`; **68.22 GiB** / `69,854 MiB` peak sampled VRAM per GPU; `request: 70.5GiB`, **72.75 GiB** projected Keystone startup/ready charge [`70.5 + 1.25 + 1.0 GiB`] — projected to fit **4× 80 GiB** [`< 73.28 GiB` managed limit] as well as **4× 96 GiB** Blackwell nodes). Runs **stock upstream `vLLM 0.35.0`** with zero engine patches and **`trust_remote_code: false`**, serving [`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) (`428B` total / `~23B` active MoE with MiniMax Sparse Attention, `232.93 GiB` across 88 `.safetensors` shards) with native `minimax_m3` reasoning and tool-call parsers, `131,072` context, and 8 concurrent streams. Sustains **52.8–51.1 tok/s** across **`0.5k–60k`** (**8.74 s** TTFT at `60k`, up to **7,284 tok/s** prefill), scales to **282 tok/s** aggregate at `C8` (**36.0 tok/s** per stream), and scores **GSM8K 243/250 (97.2%)**, **Tools 28/30 (93.3%, 0 markup leaks)**, and **MMLU-Pro 104/140 (74.3% raw; 89.7% non-truncated)**. For +67% higher single-stream and +51% higher `C8` decode throughput on SM120 Blackwell GPUs, see [sglang/minimax-m3-nvfp4-4x80gib](../../sglang/minimax-m3-nvfp4-4x80gib/).

| | |
|---|---|
| Target hardware | Projected 4× 80+ GiB Blackwell GPUs (`TP=4`, `72.75 GiB` Keystone charge per GPU < `73.28 GiB` 80 GiB managed limit) |
| Measured on | 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (SM120, 96 GiB GDDR7 per GPU), 2× 96-core AMD EPYC, x86_64 |
| System | Ubuntu 24.04.1 LTS, NVIDIA driver 610.57.04, CUDA 13.0 runtime |
| Engine | Stock `vLLM 0.35.0` (`torch 2.14.0+cu130`, `transformers 5.25.1`), no patches, `trust_remote_code: false` |
| Model | [`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) at `901464083161bf8612a29ff7ad29914cd4ab4a85` (100 pinned non-code files, 88 `.safetensors` shards, `232.93 GiB` / `58.23 GiB` per rank) |
| Topology & KV cache | `TP=4, PP=1`, `131,072` context, `8` concurrent streams, `kv_cache_dtype: auto` (`kv_cache: 6GiB` per GPU), `language_model_only: true` |
| Parsers | `reasoning_parser: minimax_m3`, `tool_call_parser: minimax_m3` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/vllm-minimax-m3-nvfp4-4x80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path vllm/minimax-m3-nvfp4-4x80gib
```

If you already have a compatible `vllm` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/vllm/minimax-m3-nvfp4-4x80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle setup shardio-vllm/shardio/vllm-minimax-m3-nvfp4-4x80gib
```

## Compatibility and sizing notes

- **Zero remote code (`language_model_only: true`):** `nvidia/MiniMax-M3-NVFP4` ships multimodal Python helpers referenced by `preprocessor_config.json`, whereas `transformers 5.25.1` and `vLLM 0.35.0` natively implement `MiniMaxM3VLConfig` and `MiniMaxM3SparseForConditionalGeneration`. Setting `language_model_only: true` and pinning the 100 non-`.py` checkpoint files runs cleanly with `trust_remote_code: false`.
- **Thinking mode control:** `MiniMax-M3`'s Jinja chat template uses `chat_template_kwargs: {"thinking_mode": "disabled"}` (or `"enabled"` / `"adaptive"`, defaulting to `"adaptive"`), wrapping reasoning in `<mm:think>...</mm:think>` which `reasoning_parser: minimax_m3` separates into `reasoning` / `reasoning_content`.

## Run it

```bash
keystone engine add ~/vllm-0.35.0-venv --name vllm
keystone deploy model --file vllm/minimax-m3-nvfp4-4x80gib/deployment.yaml --activate --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"minimax-m3-nvfp4-4x80gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **52.8 / 52.6 / 52.4 / 52.3 / 51.9 / 51.1** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **2,706 / 5,757 / 7,284 / 7,223 / 7,184 / 6,949** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 0.177 / 0.348 / 1.10 / 2.23 / 4.21 / 8.74 s |
| Concurrency aggregate median (1 / 2 / 4 / 8 streams, 5 rounds, 512 tok) | **51.9 / 93.0 / 163 / 282** tokens/s |
| Per-stream decode median (1 / 2 / 4 / 8 streams) | **52.7 / 47.5 / 41.7 / 36.0** tokens/s |
| TTFT p50 (1 / 2 / 4 / 8 streams) | 0.165 / 0.240 / 0.304 / 0.326 s |
| Sampled GPU VRAM per GPU (`bench/results.json`, 772 samples) | `65.74 GiB` lowest / **68.22 GiB** peak (`69,854 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode always_on --retrieval-tokens 56000 --tool-probes --replay-probes`): **5/6 core contract checks PASS** (evaluated under `always_on`, where `thinking_off` verifies no tag leak while thinking remains active at `reasoning_len=171`) and **5/9 probes PASS** (**5/5 coding-agent tool probes PASS**). Because `MiniMax-M3` uses `chat_template_kwargs: {"thinking_mode": "disabled"}` rather than `enable_thinking: false` (not wired into `verify_chat_contract.py`), `prefix_cache` turn 2 runs with adaptive thinking enabled and reaches its 128-token harness limit inside `<mm:think>` before emitting the needle, while still verifying **98.73% cached prompt tokens** (`7,296 / 7,390`) and a **5.27× TTFT speedup** (`1.053 → 0.200 s`).

| Manifest | Thinking on | Thinking off (`always_on`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Probes | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, 48 reasoning tok) | pass (`399`, no tag leak) | pass (`minimax_m3`) | pass | **fail** (128-tok cap in `<mm:think>`; `98.73%` hit, `1.053 → 0.200 s`, `5.27×`) | pass at 49,621 tokens (TTFT 7.26 s) | **5/9 pass** (`5/5` tool) | [JSON](bench/contract/deployment.json) |

## Accuracy

Evaluated 2026-12-26 through Keystone 0.6.0 with [eval_accuracy.py](../../tools/chat-accuracy/) (`--concurrency 8 --max-tokens 4096 --temperature 0`):

| Suite | Score | Details | Raw |
|---|---|---|---|
| **GSM8K-250** | **243 / 250 (97.2%)** | 1 length truncation, 0 HTTP errors, median 257 completion tokens | [gsm8k.json](bench/accuracy/gsm8k.json) |
| **Tools-30** | **28 / 30 (93.3%)** | 28/30 valid JSON & right function, 0 truncations, 0 markup leaks | [tools.json](bench/accuracy/tools.json) |
| **MMLU-Pro-140** | **104 / 140 (74.3%)** | 24 length truncations at 4,096 tok (`104/116 = 89.7%` non-truncated; 10/10 Math, 10/10 Economics) | [mmlu_pro.json](bench/accuracy/mmlu_pro.json) |
