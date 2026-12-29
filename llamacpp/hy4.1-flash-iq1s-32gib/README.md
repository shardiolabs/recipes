# Hy4.1-Flash GSQ-RCO IQ1_S on llama.cpp 1.2.0-dev, 32 GiB (1×131k)

Measured through Keystone 0.6.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `32 GiB` discrete GPU fit; peak VRAM **`28.55 GiB`** / `29,236 MiB`, clearing Keystone 0.6.0's 8% reserve of `29.44 GiB` on a 32 GiB card such as RTX 5090 or RTX PRO 4500 Blackwell). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram architecture ([`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) `GSQ-RCO IQ1_S`, `36.62 GiB` MoE trunk + `33.19 GiB` SSD-mapped Engram = `69.81 GiB` on disk) with **`--cpu-moe --moe-cache-mib 19456 --moe-cache-cpu-share 0`** and **`1×131,072`** `q8_0` KV cache (`5 s` warm start), keeping ~68% of MoE experts hot in VRAM to deliver **69.8–39.5 tok/s** single-stream decode across `0.5k–110k` prompts on the RTX PRO 6000 Blackwell Max-Q test host *(projected VRAM fit; speeds reflect the test host's GPU and memory bandwidth rather than a native 32 GiB card)* and **`110k` needle retrieval PASS**.

| | |
|---|---|
| Target hardware | Single 32 GiB discrete GPU (RTX 5090 / RTX PRO 4500 Blackwell) + 72 GiB host RAM |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `32 GiB` fit: **`28.55 GiB`** peak VRAM), x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `595.99.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `9835ebd`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ1_S`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Offload & MoE cache | `--cpu-moe --moe-cache-mib 19456 --moe-cache-cpu-share 0` (`per_layer_token_embd.weight` Engram table mmap'd from disk) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq1s-32gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq1s-32gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq1s-32gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq1s-32gib
```

## Sizing and architecture notes

- **Near-All-GPU speed inside 32 GiB:** Holding `19,456 MiB` (`19.0 GiB`) of dynamic MoE expert cache in GPU VRAM on top of the non-MoE layers + `131k` `q8_0` KV cache (`9.55 GiB`) lands at **`29,208 MiB` startup / `29,236 MiB` (`28.55 GiB`) post-benchmark**, comfortably inside `resources.gpu: 29GiB` (`< 29.44 GiB` 8% reserve on a 32 GiB card) while capturing the majority of active MoE experts on GPU (`69.8 tok/s` at `0.5k`, `57.4 tok/s` at `30k`, `39.5 tok/s` at `110k`).
- **Why `max_concurrent_requests: 1`:** `llama.cpp 1.2.0-dev` forces `kv_unified=true` on `hy_v4_flash` whenever `n_seq_max > 1`, triggering Keystone 0.6.0's `effective_args_mismatch` on `meta.n_ctx`.
- **Warm ready time:** **`5 s`** *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq1s-32gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq1s-32gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **5 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **69.8 / 69.5 / 67.1 / 64.0 / 57.4 / 48.9 / 39.5** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **805 / 941 / 983 / 951 / 948 / 929 / 894** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.608 / 2.14 / 8.10 / 16.8 / 31.8 / 65.0 / 124 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 14.3 / 14.4 / 14.9 / 15.6 / 17.4 / 20.4 / 25.3 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **64.2** agg / **67.1** per-stream tokens/s (TTFT p50 `0.369` s, p95 `0.388` s, TPOT `14.9` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **28.5 GiB** (`29,236 MiB` / `28.55 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **6/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `310` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **99.69%** cached (`8,291/8,317`, `10.62 → 0.20 s`, **52.26×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `146.7 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`6/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, and `tool_choice_none` fail.

## Accuracy

This recipe serves the exact pinned `AtomicChat/Hy4.1-flash-GGUF` `IQ1_S` checkpoint (`ecded506764ef675f8af4ec9c2ddf1cdf650ecf3`), which scored **GSM8K-250 241/250 (96.4%)** (`3` truncated, `0` errors) and **Tools-30 30/30 (100.0%)** (`0` leaks, `0` truncated, `0` errors) through Keystone 0.6.0 on the [48 GiB tier](../hy4.1-flash-iq1s-48gib/bench/accuracy/).
