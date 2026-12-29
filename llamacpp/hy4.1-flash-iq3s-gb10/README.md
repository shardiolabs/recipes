# Hy4.1-Flash IQ3_S Vision on llama.cpp 1.2.0-dev (1× GB10, 1×131k)

Measured through Keystone 0.6.0 on a single NVIDIA DGX Spark GB10 (`128 GB` unified memory, `121 GiB` usable, SM121 Blackwell). Serves the 220B-total / ~12B-active **Hy4.1-Flash** LatentMoE + 63.5B Engram + SigLIP2 multimodal model using [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`IQ3_S`: `72.24 GB` MoE trunk + `35.64 GB` Engram + `1.04 GB` `mmproj-Hy4.1-flash-BF16.gguf` = `101.44 GiB` on disk, KL `0.0268`, Top-1 `96.7%`) with **`1×131,072`** `q8_0` KV cache at **`110 GiB`** peak unified memory (`11 GiB` free OS headroom), delivering **21.3–10.4 tok/s** decode across `0.5k–110k` prompts (**+19% faster** and **2× longer context** plus **vision** compared to [Hy4-Flash `IQ3_M-E4` on 1× GB10](../hy4-flash-iq3me4-gb10/)), **8/9** contract probes PASS (**5/5** tool probes), and **4/5** vision checks PASS.

| | |
|---|---|
| Target hardware | 1× NVIDIA DGX Spark GB10 (`128 GB` unified memory, `121 GiB` usable, `managed_limit: 112GiB`, `free_reserve: 4GiB`) |
| Measured on | 1× NVIDIA GB10 (20-core Grace ARM64 Cortex-X925/A725, `121 GiB` unified memory) |
| System | Ubuntu 24.04.1 LTS (kernel `7.0.0-1025-nvidia`, `aarch64`), NVIDIA driver `620.85.02` |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `b65472f`, `-DGGML_CUDA=ON`) |
| Model | [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) at `e9fbf4b5030c277a1937f899050700764953d44e` (`IQ3_S` 2 shards + `mmproj-Hy4.1-flash-BF16.gguf`, Tencent Hy License) |
| Context & KV cache | `131,072` tokens × `1` slot, `q8_0` KV cache, `--flash-attn on`, multimodal vision ON |
| Keystone | `0.6.0`, `keystone start standalone` (`managed_limit: 112GiB`, `free_reserve: 4GiB`) |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-hy4.1-flash-iq3s-gb10`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/hy4.1-flash-iq3s-gb10
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/hy4.1-flash-iq3s-gb10/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-hy4.1-flash-iq3s-gb10
```

## Sizing and architecture notes

- **Why `IQ3_S` (not `Q4_K_M`) on 1× GB10:** `Xylolabs/Hy4.1-flash-GGUF` `Q4_K_M` totals `125.26 GiB (with `mmproj`; `124.29 GiB` without)` on disk, exceeding GB10's `121 GiB` usable unified memory and failing Keystone's static weight check. `IQ3_S` + `mmproj-Hy4.1-flash-BF16.gguf` totals `101.44 GiB` on disk, clearing `resources: {gpu: 98GiB, ram: 8GiB}` (`106 GiB` combined under `managed_limit: 112GiB`) and landing at **`109 GiB`** startup / **`110 GiB`** post-benchmark unified RAM (`11 GiB` OS headroom).
- **Why `max_concurrent_requests: 1`:** `llama.cpp 1.2.0-dev` (`b65472f`) forces `kv_unified=true` on `hy_v4_flash` whenever `n_seq_max > 1`, triggering Keystone 0.6.0's `effective_args_mismatch` on `meta.n_ctx`.
- **Warm ready time:** `31 s` (`34 s` initial start after download).
- **Tier comparison:** See [comparisons/hy4.1-flash-tiers](../../comparisons/hy4.1-flash-tiers/).

## Run it

1. Configure Keystone unified memory policy to allow `managed_limit: 112GiB` and `free_reserve: 4GiB`.
2. Register `llama-server` and deploy:

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-iq3s-gb10 --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-iq3s-gb10","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 31 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **21.3 / 20.7 / 20.2 / 19.0 / 17.0 / 13.5 / 10.4** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **544 / 601 / 593 / 563 / 562 / 539 / 497** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.933 / 3.37 / 13.4 / 28.4 / 53.5 / 112 / 223 s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 46.9 / 48.3 / 49.5 / 52.5 / 58.9 / 73.9 / 96.4 ms |
| Single-stream sustained generation (1 stream, 5 rounds, 512 tok) | **21.2** agg / **21.4** per-stream tokens/s (TTFT p50 `0.351` s, p95 `0.361` s, TPOT `46.7` ms) |
| Peak sampled unified memory (`bench/results.json`) | **110 GiB** (`109 GiB` startup / `110 GiB` post-benchmark `free -h`, `11 GiB` available) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Context prompt processing](bench/charts/context-prompt_tps.png)

## Serving contract & vision verification

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **5/6** core checks pass, **8/9** probes pass (**5/5** coding-agent tool probes + `stop_clipping` + `branched_prefix_replay` + `long_context_coherence`).

| Manifest | Thinking on | Thinking off (`reasoning_effort: no_think`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, `200` reasoning chars, zero tag leak) | pass (`399`, `0` reasoning chars, zero tag leak) | pass (`finish_reason: tool_calls`) | pass (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` — truncated in default thinking budget), **99.69%** cached (`8,291/8,317`, `14.81 → 0.32 s`, **46.32×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, TTFT `236.1 s`) | [JSON](bench/contract/deployment.json) |

Optional probes (`8/9` pass): only `prestream_error_survival` fails.

### Multimodal vision (`mmproj-Hy4.1-flash-BF16.gguf`)

Verified through Keystone's `/v1/chat/completions` endpoint ([bench/contract/vision.json](bench/contract/vision.json)): **4/5 checks PASS**:
- **Contrasting colors:** PASS (`Red` in `1.356 s`, `Blue` in `0.638 s`, `111` prompt tokens)
- **Multi-image order:** PASS (`red, blue` and `blue, red` in order)
- **Mixed multimodal multi-turn:** PASS (read `4271` across turns)
- **Image + tool calling:** PASS (`record_color({"color":"red"})`, `finish_reason: "tool_calls"`)
- **Single-turn digit OCR (`no_think`):** FAIL (`7352` exact, transposed `4271` → `2471` under `no_think`; same image read accurately as `4271` in `mixed_multiturn`)

## Accuracy

This recipe serves the exact pinned `Xylolabs/Hy4.1-flash-GGUF` `IQ3_S` checkpoint (`e9fbf4b5030c277a1937f899050700764953d44e`), which scored **GSM8K-250 243/250 (97.2%)** (`2` truncated, `0` errors) and **Tools-30 28/30 (93.3%)** (`28/28` valid JSON/right function/required args, `2` markup leaks, `0` truncated, `0` errors) through Keystone 0.6.0 on the [80 GiB A100 tier](../hy4.1-flash-iq3s-80gib/bench/accuracy/).
