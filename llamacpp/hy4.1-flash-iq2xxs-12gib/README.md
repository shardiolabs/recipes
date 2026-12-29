# Hy4.1-Flash GSQ-RCO IQ2_XXS on llama.cpp 1.2.0-dev, 12 GiB (1×64k)

Measured through Keystone 0.6.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `12 GiB` discrete GPU fit; peak VRAM **`10.97 GiB`** / `11,238 MiB`, clearing Keystone 0.6.0's 8% reserve of `11.04 GiB` on a 12 GiB card such as RTX 3060 12 GB or RTX 4070 12 GB). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram architecture ([`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) `GSQ-RCO IQ2_XXS`, `45.89 GiB` MoE trunk + `33.19 GiB` SSD-mapped Engram = `79.09 GiB` on disk) with `--cpu-moe --moe-cache-mib 2048 --moe-cache-cpu-share 0` and `1×65,536` `q8_0` KV cache (`4 s` warm start), delivering **23.1–20.5 tok/s** decode across `0.5k–60k` prompts and **`56k` needle retrieval PASS**.

| | |
|---|---|
| Target hardware | Single 12 GiB discrete GPU (RTX 3060 12 GB / RTX 4070 / RTX 5070) + 72 GiB host RAM |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `12 GiB` fit: **`10.97 GiB`** peak VRAM), x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `595.99.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `9835ebd`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ2_XXS`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `65,536` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Offload & MoE cache | `--cpu-moe --moe-cache-mib 2048 --moe-cache-cpu-share 0` (`per_layer_token_embd.weight` Engram table mmap'd from disk) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq2xxs-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq2xxs-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq2xxs-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq2xxs-12gib
```

## Sizing and architecture notes

- **Tight 12 GiB budget with 2 GiB GPU MoE cache:** Non-MoE GPU tensors + `1×64k` `q8_0` hybrid MLA/SWA KV cache + compute buffers (`~8.97 GiB`) plus `--moe-cache-mib 2048` land at **`11,208 MiB` startup / `11,238 MiB` (`10.97 GiB`) post-benchmark**, clearing a 12 GiB card's 8% Keystone reserve (`11.04 GiB`). On cards with display overhead or `< 12,288 MiB` reported VRAM, lower `--moe-cache-mib` to `1536` (saving `512 MiB`). Note that CPU-offloaded decode scales with host RAM bandwidth.
- **Warm ready time:** **`4 s`** *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq2xxs-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq2xxs-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **4 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **23.1 / 23.4 / 23.1 / 23.0 / 23.3 / 20.5** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **327 / 405 / 435 / 440 / 444 / 443** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 1.54 / 4.94 / 18.4 / 36.5 / 67.7 / 137 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 43.3 / 42.8 / 43.3 / 43.4 / 43.0 / 48.9 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **21.9** agg / **22.8** per-stream tokens/s (TTFT p50 `0.966` s, p95 `1.01` s, TPOT `43.8` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **11.0 GiB** (`11,238 MiB` / `10.97 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 56000 --replay-probes --tool-probes`): **5/6** core checks pass, **6/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `369` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **99.69%** cached (`8,291/8,317`, `23.49 → 0.73 s`, **32.02×** TTFT speedup) | **pass** at `56,884` tokens (`ORBIT-9481-COBALT`, TTFT `155.6 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`6/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, and `tool_choice_none` fail.

## Accuracy

This recipe serves the exact pinned `AtomicChat/Hy4.1-flash-GGUF` `IQ2_XXS` checkpoint (`ecded506764ef675f8af4ec9c2ddf1cdf650ecf3`), which scored **Tools-30 30/30 (100.0%)** (`0` leaks, `0` truncated, `0` errors) through Keystone 0.6.0 on the [24 GiB tier](../hy4.1-flash-iq2xxs-24gib/bench/accuracy/tools.json).
