# Hy4.1-Flash IQ3_S Vision on llama.cpp 1.2.0-dev, 80 GiB All-GPU (1×131k)

Measured through Keystone 0.6.0 on a single NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e). Keeps **100% of the MoE transformer trunk** plus the **BF16 SigLIP2 vision projector** (`mmproj-Hy4.1-flash-BF16.gguf`, `1.04 GB`) of [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`IQ3_S`: `72.24 GB` MoE trunk + `35.64 GB` Engram + `1.04 GB` `mmproj` = `101.44 GiB` on disk, KL `0.0268`, Top-1 `96.7%`) and `1×131,072` `q8_0` KV cache **resident in GPU VRAM** at **`70.93 GiB`** sampled peak (`70.83 GiB` / `72,533 MiB` post-vision `nvidia-smi`; `resources.gpu: 73GiB` clears Keystone 0.6.0's 8% standalone reserve) by offloading only the Engram table via `--override-tensor per_layer_token_embd.weight=CPU` and accelerating startup with `--load-mode none` (`11 s` warm start). Delivers **48.4–26.9 tok/s** decode across `0.5k–110k` prompts, **GSM8K-250 243/250 (97.2%)**, **Tools-30 28/30 (93.3%)**, **5/5 coding-agent tool probes PASS**, and **4/5 multimodal vision checks PASS**.

| | |
|---|---|
| Target hardware | Single 80 GiB discrete GPU (A100-80GB / H100-80GB / RTX PRO 6000 96GB) + 80 GiB host RAM *(static admission)* |
| Measured on | 1× NVIDIA A100-SXM4-80GB (`81,920 MiB` HBM2e), AMD EPYC 7V12, x86_64 |
| System | Ubuntu 24.04 LTS (kernel `6.8.0-155-generic`), NVIDIA driver `610.57.04` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `b65472f`, `-DGGML_CUDA=ON`) |
| Model | [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) at `e9fbf4b5030c277a1937f899050700764953d44e` (`IQ3_S` 2 shards + `mmproj-Hy4.1-flash-BF16.gguf`, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on`, multimodal vision ON |
| Tensor placement | 100% MoE trunk + BF16 vision `mmproj` All-GPU; `--override-tensor per_layer_token_embd.weight=CPU` + `--load-mode none` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq3s-80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq3s-80gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq3s-80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq3s-80gib
```

## Sizing and architecture notes

- **Why `--load-mode none` on A100-80GB:** With default mmap loading of `68.5 GiB` of GPU weights across PCIe/HBM, `llama-server` takes ~20 s to finish loading on A100-80GB, tripping Keystone 0.6.0's initial `/health` readiness window. Passing `--load-mode none` cuts model load time in half (`11 s` warm start, `12 s` cold start after download) while keeping `per_layer_token_embd.weight` on CPU RAM/disk and peak sampled GPU VRAM at **`70.93 GiB`** (`72,379 MiB` startup, `72,533 MiB` / `70.83 GiB` post-vision).
- **Admission note:** `--override-tensor per_layer_token_embd.weight=CPU` signals CPU tensor offload so Keystone 0.6.0 checks `resources.gpu + resources.ram >= total_checkpoint_bytes` (`73 + 80 = 153 GiB >= 101.44 GiB`), while `llama-server` places all non-overridden tensors on GPU (Keystone's default `n_gpu_layers: all`).
- **Why `max_concurrent_requests: 1`:** `llama.cpp 1.2.0-dev` (`b65472f`) forces `kv_unified=true` on `hy_v4_flash` whenever `n_seq_max > 1`, triggering Keystone 0.6.0's `effective_args_mismatch` on `meta.n_ctx`.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq3s-80gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq3s-80gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **11 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **48.4 / 47.5 / 45.9 / 43.3 / 39.8 / 34.0 / 26.9** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **986 / 1,044 / 1,064 / 1,031 / 1,019 / 1,009 / 883** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.510 / 1.96 / 7.56 / 15.6 / 29.5 / 59.8 / 125 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 20.7 / 21.0 / 21.8 / 23.1 / 25.1 / 29.4 / 37.1 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **48.3** agg / **49.2** per-stream tokens/s (TTFT p50 `0.205` s, p95 `0.209` s, TPOT `20.3` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **70.9 GiB** (`72,379 MiB` startup / `72,533 MiB` post-vision `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract & vision verification

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **7/9** probes pass (**5/5** coding-agent tool probes pass).

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `200` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` — truncated in default thinking budget), **99.69%** cached (`8,291/8,317`, `7.98 → 0.23 s`, **35.07×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `114.5 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`7/9` pass): `stop_clipping`, all 5 tool probes (`tool_string_json_preservation`, `tool_stream_parallel`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `tool_choice_none`), and `long_context_coherence` pass; `prestream_error_survival` and `branched_prefix_replay` fail.

### Multimodal vision (`mmproj-Hy4.1-flash-BF16.gguf`)

Verified through Keystone's `/v1/chat/completions` endpoint ([bench/contract/vision.json](bench/contract/vision.json)): **4/5 checks PASS**:
- **Contrasting colors:** PASS (`Red` in `0.641 s`, `Blue` in `0.411 s`, `111` prompt tokens)
- **Multi-image order:** PASS (`red, blue` and `blue, red` in order)
- **Mixed multimodal multi-turn:** PASS (read `4271` across turns)
- **Image + tool calling:** PASS (`record_color({"color":"red"})`, `finish_reason: "tool_calls"`)
- **Single-turn digit OCR (`no_think`):** FAIL (`7352` exact, transposed `4271` → `2471` under `no_think`; same image read accurately as `4271` in `mixed_multiturn`)

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **243/250 (97.2%)**, 2 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **28/30 (93.3%)**, 28/28 valid JSON, 28/28 right function, 28/28 required args, 2 markup leaks, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
