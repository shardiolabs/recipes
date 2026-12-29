# Hy4.1-Flash GSQ-RCO IQ2_XXS on llama.cpp 1.2.0-dev, 24 GiB (1×131k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 4000 Blackwell (24 GB GDDR7, `24,467 MiB` total). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram architecture ([`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) `GSQ-RCO IQ2_XXS`, 2 shards, `49.28 GB` MoE trunk + `35.64 GB` SSD-mapped Engram = `79.09 GiB` on disk) inside **`20.33 GiB`** peak GPU VRAM (`20,818 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 21.5GiB` clears Keystone 0.6.0's 8% standalone reserve) using `--cpu-moe --moe-cache-mib 11264 --moe-cache-cpu-share 0` with **`1×131,072`** `q8_0` KV cache, delivering **24.8–15.8 tok/s** single-stream decode across `0.5k–110k` prompts, **`110k` needle retrieval PASS**, and **30/30 (100.0%)** on Tools-30.

| | |
|---|---|
| Target hardware | Single 24 GiB discrete GPU + 72 GiB host RAM |
| Measured on | 1× NVIDIA RTX PRO 4000 Blackwell (`24,467 MiB` GDDR7), AMD EPYC 7663, x86_64 |
| System | Ubuntu 24.04.1 LTS (kernel `7.0.0-42-generic`), NVIDIA driver `615.71.09` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `b65472f`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ2_XXS`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Offload & MoE cache | `--cpu-moe --moe-cache-mib 11264 --moe-cache-cpu-share 0` (`per_layer_token_embd.weight` Engram table mmap'd from disk) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq2xxs-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq2xxs-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq2xxs-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq2xxs-24gib
```

## Sizing and architecture notes

- **11 GiB dynamic GPU MoE cache + full 131k context:** Hy4.1-Flash's hybrid MLA + SWA KV cache takes only `~1.32 GiB` for `1×131,072` `q8_0` KV, leaving room for `--moe-cache-mib 11264` on a 24 GiB card (`20,788 MiB` startup / `20,818 MiB` post-benchmark = `20.33 GiB` VRAM). Compared with the [16 GiB recipe](../hy4.1-flash-iq2xxs-16gib/), the larger MoE cache lifts decode by **1.57×** (`15.8 → 24.8 tok/s` at `0.5k`, `11.0 → 19.2 tok/s` at `60k`) and doubles context to `131k`.
- **Admission note for 24 GiB cards:** RTX PRO 4000 Blackwell reports `24,467 MiB` total VRAM (`21.98 GiB` after Keystone 0.6.0's 8% reserve), so `resources.gpu` is set to `21.5GiB`.
- **Why `max_concurrent_requests: 1`:** In `llama.cpp 1.2.0-dev` (`b65472f`), `hy_v4_flash` forces `kv_unified=true` whenever `n_seq_max > 1`, which triggers Keystone 0.6.0's `effective_args_mismatch` check on `meta.n_ctx`.
- **Warm ready time:** `22 s` *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq2xxs-24gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq2xxs-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 22 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **24.8 / 24.7 / 24.0 / 23.2 / 22.7 / 19.2 / 15.8** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **211 / 253 / 265 / 248 / 264 / 263 / 253** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 2.40 / 7.91 / 30.5 / 64.3 / 114 / 229 / 437 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 40.3 / 40.5 / 41.6 / 43.2 / 44.0 / 52.1 / 63.2 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **23.9** agg / **25.2** per-stream tokens/s (TTFT p50 `1.20` s, p95 `1.40` s, TPOT `39.7` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **20.3 GiB** (`20,818 MiB` / `20.33 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **6/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `269` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` — truncated in default thinking budget), **99.69%** cached (`8,291/8,317`, `38.02 → 0.68 s`, **56.27×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `513.6 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`6/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, and `tool_choice_none` fail.

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [Tools-30 suite](../../tools/chat-accuracy/):

- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, 0 markup leaks, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
