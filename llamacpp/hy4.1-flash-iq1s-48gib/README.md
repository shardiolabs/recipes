# Hy4.1-Flash GSQ-RCO IQ1_S on llama.cpp 1.2.0-dev, 48 GiB All-GPU (1×131k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX 6000 Ada Generation (48 GB GDDR6 ECC, SM89 Ada). Keeps **100% of the MoE transformer trunk** of [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) (`GSQ-RCO IQ1_S`, `39.32 GB` MoE trunk + `35.64 GB` SSD-mapped Engram table = `69.81 GiB` on disk) plus `1×131,072` `q8_0` KV cache **resident in GPU VRAM** at **`38.76 GiB`** (`39,694 MiB` `nvidia-smi`, only `4.1 GiB` host RAM used) by offloading only the Engram table via `--override-tensor per_layer_token_embd.weight=CPU`. Delivers **64.2–36.0 tok/s** decode and **1,536–1,916 tok/s** prefill across `0.5k–110k` prompts (**2.3×–2.6× faster decode** and **6.1×–7.1× faster prefill** than offloaded 24 GiB on RTX PRO 4000), `5 s` warm start, **GSM8K-250 241/250 (96.4%)**, and **Tools-30 30/30 (100.0%)**.

| | |
|---|---|
| Target hardware | Single 48 GiB discrete GPU (RTX 6000 Ada / L40S / A6000) + 48 GiB host RAM *(static admission; ~4.1 GiB RAM active with SSD-mapped Engram)* |
| Measured on | 1× NVIDIA RTX 6000 Ada Generation (`49,140 MiB` GDDR6 ECC), AMD EPYC 9654, x86_64 |
| System | Ubuntu 22.04 LTS (kernel `5.15.0-91-generic`), NVIDIA driver `610.57.04` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `b65472f`, `-DGGML_CUDA=ON`) |
| Model | [`AtomicChat/Hy4.1-flash-GGUF`](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) at `ecded506764ef675f8af4ec9c2ddf1cdf650ecf3` (`IQ1_S`, 2 pinned shards, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Tensor placement | 100% MoE trunk All-GPU; `--override-tensor per_layer_token_embd.weight=CPU` keeps the `35.64 GB` Engram table mmap'd from disk |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq1s-48gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq1s-48gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq1s-48gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq1s-48gib
```

## Sizing and architecture notes

- **All-GPU MoE trunk inside 48 GiB:** Because the `35.64 GB` Engram lookup table (`per_layer_token_embd.weight`) is indexed sparsely per token via mmap rather than dense GEMMs, placing only `per_layer_token_embd.weight=CPU` keeps all 156B MoE weights + MLA/SWA attention + `131k` KV cache 100% in VRAM (**`39,694 MiB` / `38.76 GiB`**) with zero expert offloading and only **`4.1 GiB`** resident host RAM.
- **Admission note:** `--override-tensor per_layer_token_embd.weight=CPU` signals CPU tensor offload so Keystone 0.6.0 verifies `resources.gpu + resources.ram >= total_checkpoint_bytes` (`44 + 48 = 92 GiB >= 69.81 GiB`), while `llama-server` offloads all remaining layers to CUDA (Keystone's default `n_gpu_layers: all`).
- **Why `max_concurrent_requests: 1`:** `llama.cpp 1.2.0-dev` (`b65472f`) forces `kv_unified=true` on `hy_v4_flash` whenever `n_seq_max > 1`, triggering Keystone 0.6.0's `effective_args_mismatch` on `meta.n_ctx`.
- **Warm ready time:** **`5 s`** (`7 s` initial start after download).
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq1s-48gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq1s-48gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **5 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **64.2 / 62.7 / 60.4 / 58.0 / 54.5 / 48.0 / 36.0** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **1,725 / 1,916 / 1,883 / 1,743 / 1,744 / 1,665 / 1,536** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.295 / 1.05 / 4.26 / 9.18 / 17.3 / 36.3 / 72.0 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 15.6 / 15.9 / 16.6 / 17.2 / 18.4 / 20.8 / 27.8 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **64.2** agg / **65.1** per-stream tokens/s (TTFT p50 `0.115` s, p95 `0.118` s, TPOT `15.4` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **38.8 GiB** (`39,694 MiB` / `38.76 GiB` `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **6/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `296` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` — truncated in default thinking budget), **99.69%** cached (`8,291/8,317`, `4.71 → 0.12 s`, **40.33×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `74.6 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`6/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, and `tool_choice_none` fail.

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **241/250 (96.4%)**, 3 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, 0 markup leaks, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
