# Hy4.1-Flash IQ2_M Vision on llama.cpp 1.2.0-dev, 64 GiB All-GPU (1×131k)

Measured through Keystone 0.6.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `64 GiB` discrete GPU fit; peak VRAM **`56.10 GiB`** / `57,442 MiB`, clearing Keystone 0.6.0's 8% standalone reserve of `58.88 GiB` on a 64 GiB GPU). Keeps **100% of the MoE transformer trunk** (`52.40 GiB`) plus the **BF16 SigLIP2 vision projector** (`0.97 GiB`) of [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`IQ2_M`, KL `0.1084`, Top-1 `93.6%`) and `1×131,072` `q8_0` KV cache **resident in GPU VRAM** while offloading only the `33.19 GiB` Engram table to SSD via `--override-tensor per_layer_token_embd.weight=CPU` (`9 s` warm start). Delivers **73.3–40.3 tok/s** decode and **1,647–1,988 tok/s** prefill across `0.5k–110k` prompts, **GSM8K-250 243/250 (97.2%)**, **Tools-30 28/30 (93.3%)**, **`7/9` probes**, and **`3/5` vision checks**.

| | |
|---|---|
| Target hardware | Single 64 GiB discrete GPU + 48 GiB host RAM *(static admission; Engram mmap'd from SSD)* |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (projected `64 GiB` fit: **`56.10 GiB`** peak VRAM), x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `595.99.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `9835ebd`, `-DGGML_CUDA=ON`) |
| Model | [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) at `43d19f372df885d74b6eb2ff8628e2627dfba9f4` (`IQ2_M` 2 shards + `mmproj-Hy4.1-flash-BF16.gguf`, `86.56 GiB` on disk, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on`, multimodal vision ON |
| Tensor placement | 100% MoE trunk + BF16 vision `mmproj` All-GPU; `--override-tensor per_layer_token_embd.weight=CPU` + `--load-mode none` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq2m-64gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq2m-64gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq2m-64gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq2m-64gib
```

## Sizing and architecture notes

- **64 GiB All-GPU + Vision sweet spot:** By keeping only the sparse Engram lookup table (`per_layer_token_embd.weight`, `33.19 GiB`) mmap'd on SSD, the full `52.40 GiB` `IQ2_M` MoE trunk + `0.97 GiB` BF16 SigLIP2 projector + `1×131k` `q8_0` KV cache fits inside **`57,304 MiB` startup / `57,442 MiB` (`56.10 GiB`) post-benchmark VRAM**, comfortably inside `resources.gpu: 58GiB` (`< 58.88 GiB` 8% reserve on 64 GiB) while matching `IQ3_S`'s GSM8K score (**`97.2%`**).
- **Why `max_concurrent_requests: 1`:** `llama.cpp 1.2.0-dev` forces `kv_unified=true` on `hy_v4_flash` whenever `n_seq_max > 1`, triggering Keystone 0.6.0's `effective_args_mismatch` on `meta.n_ctx`.
- **Warm ready time:** **`9 s`** *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq2m-64gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq2m-64gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **9 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **73.3 / 72.0 / 69.1 / 65.4 / 59.6 / 50.5 / 40.3** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **1,742 / 1,988 / 1,987 / 1,874 / 1,885 / 1,793 / 1,647** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.294 / 1.02 / 4.03 / 8.52 / 16.0 / 33.7 / 67.3 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 13.6 / 13.9 / 14.5 / 15.3 / 16.8 / 19.8 / 24.8 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **73.2** agg / **74.5** per-stream tokens/s (TTFT p50 `0.131` s, p95 `0.132` s, TPOT `13.4` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **56.1 GiB** (`57,442 MiB` / `56.10 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract & vision verification

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **7/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `194` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **99.69%** cached (`8,291/8,317`, `4.15 → 0.15 s`, **26.97×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `65.6 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`7/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `tool_choice_none`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival` and `tool_stream_parallel` fail.

### Multimodal vision (`mmproj-Hy4.1-flash-BF16.gguf`)

Verified through Keystone's `/v1/chat/completions` endpoint ([bench/contract/vision.json](bench/contract/vision.json)): **3/5 checks PASS**:
- **Contrasting colors:** PASS (`Red` in `0.403 s`, `Blue` in `0.259 s`)
- **Multi-image order:** PASS (`red, blue` and `blue, red`)
- **Image + tool calling:** PASS (`record_color({"color":"red"})`, `finish_reason: "tool_calls"`)
- **Single-turn digit OCR (`no_think`):** FAIL (`7352` exact, transposed `4271` → `2471`)
- **Mixed multimodal multi-turn:** FAIL (`4471` instead of `4271`)

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **243/250 (97.2%)**, 2 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **28/30 (93.3%)**, 28/28 valid JSON, 28/28 right function, 28/28 required args, 2 markup leaks, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
