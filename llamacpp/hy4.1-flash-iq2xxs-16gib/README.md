# Hy4.1-Flash GSQ-RCO IQ2_XXS on llama.cpp 1.2.0-dev, 16 GiB (1×64k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, SM120 Blackwell). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram architecture ([`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) `GSQ-RCO IQ2_XXS`, 2 shards, `49.28 GB` MoE trunk + `35.64 GB` SSD-mapped Engram = `79.09 GiB` on disk) inside **`13.19 GiB`** peak GPU VRAM (`13,502 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 14GiB` clears Keystone 0.6.0's 8% standalone reserve) using `--cpu-moe --moe-cache-mib 4800 --moe-cache-cpu-share 0` with `1×65,536` `q8_0` KV cache (`681 MiB` for hybrid MLA + SWA), delivering **15.8–11.0 tok/s** single-stream decode across `0.5k–60k` prompts.

| | |
|---|---|
| Target hardware | Single 16 GiB discrete GPU + 72 GiB host RAM |
| Measured on | 1× NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, `16,311 MiB` total), AMD EPYC 7763, x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `620.70.06` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `b65472f`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ2_XXS`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `65,536` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Offload & MoE cache | `--cpu-moe --moe-cache-mib 4800 --moe-cache-cpu-share 0` (`per_layer_token_embd.weight` Engram table mmap'd from disk) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq2xxs-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq2xxs-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq2xxs-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq2xxs-16gib
```

## Sizing and architecture notes

- **VRAM budget inside 16 GiB:** Non-MoE GPU tensors (`6.76 GiB`) + `1×64k` `q8_0` hybrid MLA/SWA KV cache (`0.67 GiB`) + CUDA compute buffers (`~0.82 GiB`) leave headroom for a `4,800 MiB` dynamic GPU MoE expert cache (`--moe-cache-mib 4800`), landing at **`13,468 MiB` (`13.15 GiB`)** at startup and **`13,502 MiB` (`13.19 GiB`)** post-benchmark. (`--moe-cache-mib 8192` OOMs on 16 GiB.)
- **Why `max_concurrent_requests: 1`:** In `llama.cpp 1.2.0-dev` (`b65472f`), `hy_v4_flash` forces `kv_unified=true` whenever `n_seq_max > 1`, reporting the aggregate KV pool as `meta.n_ctx` rather than per-slot `context_length`, which Keystone 0.6.0 rejects with `effective_args_mismatch`. At `max_concurrent_requests: 1`, `meta.n_ctx == context_length` (`65,536`).
- **Warm ready time:** `19 s` warm start (`21 s` initial start after download).
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/) for the full 16 GiB → 24 GiB → 48 GiB → 80 GiB → GB10 → H200 comparison and engine evaluation matrix.

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq2xxs-16gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq2xxs-16gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 19 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **15.8 / 15.5 / 14.8 / 13.9 / 13.3 / 11.0** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **166 / 198 / 198 / 191 / 192 / 182** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 3.03 / 10.3 / 40.1 / 83.7 / 158 / 331 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 63.3 / 64.6 / 67.3 / 71.9 / 75.2 / 91.1 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **13.1** agg / **13.8** per-stream tokens/s (TTFT p50 `1.96` s, p95 `2.12` s, TPOT `72.4` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **13.2 GiB** (`13,502 MiB` / `13.19 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 56000 --replay-probes --tool-probes`): **3/6** core checks pass, **5/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `269` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | fail (empty content inside default thinking budget before JSON emission) | fail on answer needle (`turn2_answer_has_needle: false` — truncated in default thinking budget), **99.69%** cached (`8,291/8,317`, `54.33 → 1.23 s`, **44.21×** TTFT speedup) | fail at `56,884` tokens (`content: ""`, hit 512-token reasoning cap; TTFT `392.6 s`) | [JSON](bench/contract/deployment.json) |

Notes on failed checks:
- **Prefix cache KV reuse works (`99.69%` hit rate, `44.21×` speedup)**, but Hy4.1-Flash's default `high` reasoning verbosity consumes the short contract turn-2 `max_tokens` budget before emitting the final answer unless `reasoning_effort: "no_think"` or a larger `max_tokens` is passed. The same thinking-budget exhaustion caused the `json_schema` and `56k` retrieval checks to return empty `content` at 16 GiB (whereas the identical `IQ2_XXS` checkpoint passed both `json_schema` and `110k` retrieval on [24 GiB](../hy4.1-flash-iq2xxs-24gib/)).
- Optional probes (`5/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, `tool_choice_none`, and `branched_prefix_replay` fail.

## Accuracy

This recipe serves the exact pinned `AtomicChat/Hy4.1-flash-GGUF` `IQ2_XXS` checkpoint (`ecded506764ef675f8af4ec9c2ddf1cdf650ecf3`), which scored **30/30 (100.0%)** on Tools-30 (`0` leaks, `0` truncated, `0` errors) when measured through Keystone 0.6.0 on the [24 GiB tier](../hy4.1-flash-iq2xxs-24gib/bench/accuracy/tools.json).
