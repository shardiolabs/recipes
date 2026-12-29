# Hy4.1-Flash GSQ-RCO IQ1_S on llama.cpp 1.2.0-dev, 36 GiB (1×131k)

Measured through Keystone 0.6.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `36 GiB` discrete GPU fit; peak VRAM **`32.05 GiB`** / `32,822 MiB`, clearing Keystone 0.6.0's 8% reserve of `33.12 GiB` on a 36 GiB GPU). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram architecture ([`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) `GSQ-RCO IQ1_S`, `36.62 GiB` MoE trunk + `33.19 GiB` SSD-mapped Engram = `69.81 GiB` on disk) with **`--cpu-moe --moe-cache-mib 23040 --moe-cache-cpu-share 0`** and **`1×131,072`** `q8_0` KV cache (`5 s` warm start), keeping ~80% of MoE experts hot in VRAM to deliver **71.8–40.1 tok/s** decode and **942–1,165 tok/s** prefill across `0.5k–110k` prompts and **`110k` needle retrieval PASS**.

| | |
|---|---|
| Target hardware | Single 36 GiB discrete GPU + 72 GiB host RAM |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `36 GiB` fit: **`32.05 GiB`** peak VRAM), x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `595.99.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `9835ebd`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ1_S`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Offload & MoE cache | `--cpu-moe --moe-cache-mib 23040 --moe-cache-cpu-share 0` (`per_layer_token_embd.weight` Engram table mmap'd from disk) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq1s-36gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq1s-36gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq1s-36gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq1s-36gib
```

## Sizing and architecture notes

- **~80% MoE cache inside 36 GiB:** Raising `--moe-cache-mib` from `19456` ([32 GiB](../hy4.1-flash-iq1s-32gib/)) to `23040` (`22.5 GiB`) lifts prefill by **+18%** (`983 → 1,165 tok/s` at `8k`) and sustained C1 generation from `64.2 → 68.5 tok/s` while holding peak VRAM at **`32,794 MiB` startup / `32,822 MiB` (`32.05 GiB`) post-benchmark** (`resources.gpu: 33GiB`, safely inside `33.12 GiB` 8% reserve).
- **Warm ready time:** **`5 s`** *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq1s-36gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq1s-36gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **5 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **71.8 / 71.2 / 68.8 / 65.4 / 59.2 / 49.9 / 40.1** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **942 / 1,109 / 1,165 / 1,120 / 1,136 / 1,105 / 1,052** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.520 / 1.81 / 6.86 / 14.3 / 26.5 / 54.8 / 105 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 13.9 / 14.0 / 14.5 / 15.3 / 16.9 / 20.0 / 24.9 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **68.5** agg / **71.2** per-stream tokens/s (TTFT p50 `0.300` s, p95 `0.302` s, TPOT `14.0` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **32.1 GiB** (`32,822 MiB` / `32.05 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **6/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `310` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **99.69%** cached (`8,291/8,317`, `8.65 → 0.18 s`, **47.24×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `122.4 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`6/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, and `tool_choice_none` fail.

## Accuracy

This recipe serves the exact pinned `AtomicChat/Hy4.1-flash-GGUF` `IQ1_S` checkpoint (`ecded506764ef675f8af4ec9c2ddf1cdf650ecf3`), which scored **GSM8K-250 241/250 (96.4%)** (`3` truncated, `0` errors) and **Tools-30 30/30 (100.0%)** (`0` leaks, `0` truncated, `0` errors) through Keystone 0.6.0 on the [48 GiB tier](../hy4.1-flash-iq1s-48gib/bench/accuracy/).
