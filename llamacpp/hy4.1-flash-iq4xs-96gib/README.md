# Hy4.1-Flash IQ4_XS Vision on llama.cpp 1.2.0-dev, 96 GiB All-GPU (1×131k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB GDDR7 ECC, `97,887 MiB` total). Keeps **100% of the 4-bit MoE transformer trunk** (`80.97 GiB`) plus the **BF16 SigLIP2 vision projector** (`0.97 GiB`) of [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`IQ4_XS`, KL `0.0164`, Top-1 `97.3%`) and `1×131,072` `q8_0` KV cache **resident in GPU VRAM** at **`84.67 GiB`** (`86,704 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 87GiB` clears RTX PRO 6000's `87.9 GiB` Keystone 8% limit) while offloading only the `33.19 GiB` Engram table to SSD via `--override-tensor per_layer_token_embd.weight=CPU` (`10 s` warm start). Delivers **76.5–41.3 tok/s** decode and **1,787–2,166 tok/s** prefill across `0.5k–110k` prompts, **GSM8K-250 242/250 (96.8%)**, **Tools-30 29/30 (96.7%)**, and **4/5 multimodal vision checks PASS**.

| | |
|---|---|
| Target hardware | Single 96 GiB discrete GPU (RTX PRO 6000 Blackwell 96 GB / H100 NVL 94 GB) + 48 GiB host RAM *(static admission)* |
| Measured on | 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`97,887 MiB` GDDR7 ECC), x86_64 |
| System | Ubuntu 24.04.4 LTS (kernel `7.0.0-38-generic`), NVIDIA driver `595.99.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `9835ebd`, `-DGGML_CUDA=ON`) |
| Model | [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) at `43d19f372df885d74b6eb2ff8628e2627dfba9f4` (`IQ4_XS` 2 shards + `mmproj-Hy4.1-flash-BF16.gguf`, `115.14 GiB` on disk, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on`, multimodal vision ON |
| Tensor placement | 100% MoE trunk + BF16 vision `mmproj` All-GPU; `--override-tensor per_layer_token_embd.weight=CPU` + `--load-mode none` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq4xs-96gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq4xs-96gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq4xs-96gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq4xs-96gib
```

## Sizing and architecture notes

- **Highest-fidelity single-card `llama.cpp` recipe:** `Xylolabs IQ4_XS` cuts KL divergence vs. BF16 to **`0.0164`** (`97.3%` Top-1 match, vs. `0.0268` for `IQ3_S` and `0.1084` for `IQ2_M`), fitting the entire `80.97 GiB` MoE trunk + `0.97 GiB` BF16 vision projector + `131k` `q8_0` KV cache inside **`86,566 MiB` startup / `86,704 MiB` (`84.67 GiB`) post-benchmark VRAM** while keeping the `33.19 GiB` Engram table mmap'd on SSD.
- **Admission note for 96 GiB cards:** RTX PRO 6000 reports `97,887 MiB` (`95.59 GiB`), giving an `87.9 GiB` Keystone 0.6.0 standalone GPU limit (`8%` reserve), so `resources.gpu` is set to `87GiB`.
- **Why `max_concurrent_requests: 1`:** `llama.cpp 1.2.0-dev` forces `kv_unified=true` on `hy_v4_flash` whenever `n_seq_max > 1`, triggering Keystone 0.6.0's `effective_args_mismatch` on `meta.n_ctx`.
- **Warm ready time:** **`10 s`** *(observed from `keystone start --wait` during the 2026-12-26 run)*.
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq4xs-96gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq4xs-96gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | **10 s** |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **76.5 / 75.0 / 71.7 / 68.0 / 61.7 / 52.1 / 41.3** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **1,880 / 2,149 / 2,166 / 2,046 / 2,058 / 1,957 / 1,787** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.270 / 0.948 / 3.68 / 7.80 / 14.7 / 30.9 / 62.0 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 13.1 / 13.3 / 13.9 / 14.7 / 16.2 / 19.2 / 24.2 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **76.4** agg / **77.6** per-stream tokens/s (TTFT p50 `0.115` s, p95 `0.119` s, TPOT `12.9` ms) |
| Peak sampled GPU VRAM (`bench/results.json`) | **84.7 GiB** (`86,704 MiB` / `84.67 GiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract & vision verification

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **6/9** probes pass.

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `205` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **99.69%** cached (`8,291/8,317`, `3.73 → 0.14 s`, **26.16×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `60.5 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`6/9` pass): `stop_clipping`, `tool_string_json_preservation`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival`, `tool_stream_parallel`, and `tool_choice_none` fail.

### Multimodal vision (`mmproj-Hy4.1-flash-BF16.gguf`)

Verified through Keystone's `/v1/chat/completions` endpoint ([bench/contract/vision.json](bench/contract/vision.json)): **4/5 checks PASS**:
- **Contrasting colors:** PASS (`Red` in `0.368 s`, `Blue` in `0.233 s`)
- **Multi-image order:** PASS (`red, blue` and `blue, red`)
- **Mixed multimodal multi-turn:** PASS (read `4271` across turns)
- **Image + tool calling:** PASS (`record_color({"color":"red"})`, `finish_reason: "tool_calls"`)
- **Single-turn digit OCR (`no_think`):** FAIL (`7352` exact, transposed `4271` → `2471`)

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **242/250 (96.8%)**, 2 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **29/30 (96.7%)**, 29/29 valid JSON, 29/29 right function, 29/29 required args, 1 markup leak, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
