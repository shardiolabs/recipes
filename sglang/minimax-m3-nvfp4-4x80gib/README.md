# MiniMax-M3 NVFP4 on stock SGLang 1.0.1 (4× 80+ GiB Blackwell GPUs, TP=4, zero remote code)

Measured through Keystone 0.6.0 on 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`TP=4, PP=1`; **66.73 GiB** / `68,332 MiB` peak sampled VRAM per GPU; `request: 70.5GiB`, `kv_cache: 10.5GiB`, **72.75 GiB** projected Keystone startup/ready charge [`70.5 + 1.25 + 1.0 GiB`] — projected to fit **4× 80 GiB** [`< 73.28 GiB` managed limit] as well as **4× 96 GiB** Blackwell nodes). Runs **stock upstream `SGLang 1.0.1`** with zero engine patches and **`trust_remote_code: false`**, serving [`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) (`428B` total / `~23B` active MoE with MiniMax Sparse Attention, `232.93 GiB` across 88 `.safetensors` shards) with native `minimax-m3` reasoning and tool-call parsers, `131,072` context, and 8 concurrent streams. Sustains **88.4–81.6 tok/s** across **`0.5k–60k`** (**+67% faster** than [vLLM 0.35.0](../../vllm/minimax-m3-nvfp4-4x80gib/) without a drafter; **10.4 s** TTFT at `60k`, up to **6,203 tok/s** prefill), scales to **426 tok/s** aggregate at `C8` (**53.8 tok/s** per stream, **108 ms** `C8` TTFT p50), and achieves **Tools 30/30 (100.0%, 0 markup leaks)**.

| | |
|---|---|
| Target hardware | Projected 4× 80+ GiB Blackwell GPUs (`TP=4`, `72.75 GiB` Keystone charge per GPU < `73.28 GiB` 80 GiB managed limit) |
| Measured on | 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (SM120, 96 GiB GDDR7 per GPU), 2× 96-core AMD EPYC, x86_64 |
| System | Ubuntu 24.04.1 LTS, NVIDIA driver 610.57.04, CUDA 13.2 toolkit (`nvcc` + `nvrtc` + `curand` for FlashInfer/DeepGEMM JIT) |
| Engine | Stock `SGLang 1.0.1` (`torch 2.15.0+cu132`, `transformers 5.19.0`), no patches, `trust_remote_code: false` |
| Model | [`nvidia/MiniMax-M3-NVFP4`](https://huggingface.co/nvidia/MiniMax-M3-NVFP4) at `901464083161bf8612a29ff7ad29914cd4ab4a85` (100 pinned non-code files, 88 `.safetensors` shards, `232.93 GiB` / `58.23 GiB` per rank) |
| Topology & KV cache | `TP=4, PP=1`, `131,072` context, `8` concurrent streams, `bfloat16` KV cache (`kv_cache: 10.5GiB` per GPU), `language_model_only: true` |
| Parsers | `reasoning_parser: minimax-m3`, `tool_call_parser: minimax-m3` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/sglang-minimax-m3-nvfp4-4x80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path sglang/minimax-m3-nvfp4-4x80gib
```

If you already have a compatible `sglang` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/sglang/minimax-m3-nvfp4-4x80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle setup shardio-sglang/shardio/sglang-minimax-m3-nvfp4-4x80gib
```

## Compatibility and sizing notes

- **Zero remote code (`language_model_only: true`):** `SGLang 1.0.1` natively implements `MiniMaxM3VLConfig` and `MiniMaxM3Nvfp4MoE`. Setting `language_model_only: true` and omitting the 4 repository `.py` files avoids `AutoProcessor` remote-code execution (`trust_remote_code: false`).
- **CUDA 13.2 JIT headers on first start:** DeepGEMM and FlashInfer (`fp4_quantization_120f` and `fused_moe_120`) require `nvcc >= 12.9` plus `curand_kernel.h` and `nvrtc.h` (`cuda-minimal-build-13-2`, `libcurand-dev-13-2`, `cuda-nvrtc-dev-13-2`) on cold start (~9 min initial compile; cached on subsequent starts).
- **KV pool sizing (`kv_cache: 10.5GiB`):** Keeping `request: 70.5GiB` while allocating `kv_cache: 10.5GiB` per GPU raises SGLang's static memory fraction so the MSA sparse-attention indexer and BF16 KV pool cover `60k+` prompts comfortably within `66.73 GiB` per GPU.

## Run it

```bash
keystone engine add ~/sglang-1.0.1-venv --name sglang --deep-park disabled
keystone deploy model --file sglang/minimax-m3-nvfp4-4x80gib/deployment.yaml --activate --wait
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
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **88.4 / 86.9 / 86.3 / 85.6 / 84.1 / 81.6** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **4,500 / 5,134 / 6,006 / 6,203 / 6,034 / 5,849** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 0.110 / 0.396 / 1.33 / 2.58 / 5.00 / 10.4 s |
| Concurrency aggregate median (1 / 2 / 4 / 8 streams, 5 rounds, 512 tok) | **87.3 / 156 / 261 / 426** tokens/s |
| Per-stream decode median (1 / 2 / 4 / 8 streams) | **88.1 / 79.0 / 66.0 / 53.8** tokens/s |
| TTFT p50 (1 / 2 / 4 / 8 streams) | 0.069 / 0.096 / 0.099 / 0.108 s |
| Sampled GPU VRAM per GPU (`bench/results.json`, 538 samples) | `66.54 GiB` lowest / **66.73 GiB** peak (`68,332 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode always_on --retrieval-tokens 56000 --tool-probes --replay-probes`): **5/6 core contract checks PASS** (evaluated under `always_on`, where `thinking_off` verifies no tag leak while thinking remains active at `reasoning_len=150`) and **7/9 probes PASS** (**5/5 coding-agent tool probes PASS**, `stop_clipping` PASS, and `49,647`-token `long_context_coherence` PASS with `unique_4gram_ratio: 1.0`). As with vLLM, `MiniMax-M3`'s Jinja chat template disables thinking via `chat_template_kwargs: {"thinking_mode": "disabled"}` (not wired into `verify_chat_contract.py`), so under `--thinking-off-mode always_on` `prefix_cache` turn 2 hits its 128-token harness limit inside `<mm:think>`, while recording **99.68% cached prompt tokens** (`7,366 / 7,390`) and a **13.63× TTFT speedup** (`1.279 → 0.094 s`).

| Manifest | Thinking on | Thinking off (`always_on`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Probes | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, no tag leak) | pass (`minimax-m3`) | pass | **fail** (128-tok cap in `<mm:think>`; `99.68%` hit, `1.279 → 0.094 s`, `13.63×`) | pass at 49,621 tokens (TTFT 8.58 s) | **7/9 pass** (`5/5` tool, `stop_clipping`, `49.6k` coherence) | [JSON](bench/contract/deployment.json) |

## Accuracy

- **Tools-30 (`SGLang 1.0.1` `minimax-m3` parser):** **30 / 30 (100.0%)**, 0 truncations, 0 markup leaks ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
- **Checkpoint math & general reasoning (`nvidia/MiniMax-M3-NVFP4` @ `901464083161bf8612a29ff7ad29914cd4ab4a85`):** **GSM8K-250 243 / 250 (97.2%)** and **MMLU-Pro-140 104 / 140 (74.3% raw; 89.7% non-truncated)**, evaluated on the identical pinned weights in [vllm/minimax-m3-nvfp4-4x80gib](../../vllm/minimax-m3-nvfp4-4x80gib/).
