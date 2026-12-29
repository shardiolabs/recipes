# Hy4.1-Flash GSQ-RCO IQ1_S on llama.cpp 1.2.0-dev, 8 GiB (1×32k)

Measured through Keystone 0.6.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `8 GiB` discrete GPU fit; peak VRAM **`6.30 GiB`** / `6,450 MiB`, clearing Keystone 0.6.0's 8% reserve of `7.36 GiB` on an 8 GiB card). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram model ([`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) `GSQ-RCO IQ1_S`, `36.62 GiB` MoE trunk + `33.19 GiB` SSD-mapped Engram = `69.81 GiB` on disk) with `--cpu-moe` and `--override-tensor (per_layer_token_embd|token_embd|output)\.weight=CPU` plus `1×32,768` `q8_0` KV cache (`3 s` warm start), delivering **17.6–13.4 tok/s** decode across `0.5k–30k` prompts and **`28k` needle retrieval PASS**.

| | |
|---|---|
| Target hardware | Single 8 GiB discrete GPU + 72 GiB host RAM |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `8 GiB` fit: **`6.30 GiB`** peak VRAM), x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `595.99.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `9835ebd`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ1_S`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `32,768` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Offload | `--cpu-moe --override-tensor (per_layer_token_embd\|token_embd\|output)\.weight=CPU` (keeps attention + KV cache on GPU, MoE/embeddings in RAM, Engram mmap'd on SSD) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq1s-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq1s-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq1s-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq1s-8gib
```

## Sizing and architecture notes

- **Fitting a 220B model into 8 GiB VRAM:** Moving the MoE experts (`--cpu-moe`) plus `token_embd.weight`, `output.weight`, and `per_layer_token_embd.weight` to host CPU/SSD via a single regex `--override-tensor` flag leaves only the attention projections, `1×32k` `q8_0` hybrid MLA/SWA KV cache, and CUDA compute buffers in VRAM: **`6,422 MiB` startup / `6,450 MiB` (`6.30 GiB`) post-benchmark** (`resources.gpu: 7GiB`, safely under `7.36 GiB`). Note that CPU-offloaded speed scales with host memory bandwidth (the measurement host provides multi-channel server DDR5; dual-channel desktop DDR5 will see proportionally lower decode rates).
- **Warm ready time:** **`3 s`** *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq1s-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq1s-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **3 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **17.6 / 13.4 / 13.2 / 12.8 / 13.4** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | **340 / 407 / 441 / 445 / 471** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 1.50 / 4.92 / 18.4 / 35.9 / 64.0 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k | 56.9 / 74.7 / 75.9 / 78.2 / 74.5 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **13.7** agg / **14.1** per-stream tokens/s (TTFT p50 `0.927` s, p95 `0.948` s, TPOT `71.1` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **6.30 GiB** (`6,450 MiB` / `6.30 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes --tool-probes`): **5/6** core checks pass, **5/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `295` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **99.69%** cached (`8,291/8,317`, `21.21 → 0.71 s`, **29.88×** TTFT speedup) | **pass** at `28,456` tokens (`ORBIT-9481-COBALT`, TTFT `70.3 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`5/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, `tool_choice_none`, and `branched_prefix_replay` fail.

## Accuracy

This recipe serves the exact pinned `AtomicChat/Hy4.1-flash-GGUF` `IQ1_S` checkpoint (`ecded506764ef675f8af4ec9c2ddf1cdf650ecf3`), which scored **GSM8K-250 241/250 (96.4%)** (`3` truncated, `0` errors) and **Tools-30 30/30 (100.0%)** (`0` leaks, `0` truncated, `0` errors) through Keystone 0.6.0 on the [48 GiB tier](../hy4.1-flash-iq1s-48gib/bench/accuracy/).
