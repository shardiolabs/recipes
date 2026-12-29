# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-IQ3_S Vision (`llama.cpp`, 24 GiB)

Multimodal recipe pairing **Unsloth Dynamic 3.5 `UD-IQ3_S`** (`17.10 GiB` backbone + `10.73 GiB` `IQ4_NL` PLE streamed lazily on CPU) with `mmproj-BF16.gguf` (`0.84 GiB`) at revision `b068eeccbecff93347583944ec4d42bca763b8ce`.

Upgrades the 24 GiB vision tier over old `UD-IQ4_XS` ([qwen4-35b-a3b-iq4xs-24gib-vision](../qwen4-35b-a3b-iq4xs-24gib-vision/), `1×16k`, `21.10 GiB` peak) with **`2×` the context window (`1×32k` vs. `1×16k`)**, **`2.01 GiB` smaller backbone weights** (`17.10` vs. `19.11 GiB` → `~19.1 GiB` projected discrete peak vs. `21.10 GiB`, comfortably inside `resources: {gpu: 20.5GiB, ram: 16GiB}`), and **`119/140 (85.0%)` MMLU-Pro-140** ([artifacts](../qwen4-35b-a3b-ud35-iq3s-24gib/bench/accuracy/)).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-ud35-iq3s-24gib-vision`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-ud35-iq3s-24gib-vision
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-ud35-iq3s-24gib-vision/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-ud35-iq3s-24gib-vision
```

## Hardware & environment

- **Target tier:** 24 GiB discrete GPUs (`resources: {gpu: 20.5GiB, ram: 16GiB}`)
- **Validated on:** 1× NVIDIA GB10 128 GB unified memory, aarch64
- **Keystone:** `0.6.0` (`keystone start standalone`)
- **Engine:** `llama.cpp` `1.2.0-dev` (commit `e251ff1`, Qwen4 + `mtmd` vision)
- **Measured:** `2026-12-28`

## Pinned files

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf` | 18,365,120,608 | `2a4b83f05d1f335012f9dc1368c8ddfc7ab409d4a00361c6fe8931e075be80bf` |
| `UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-ud35-iq3s-24gib-vision/deployment.yaml
keystone start deployment qwen4-35b-a3b-ud35-iq3s-24gib-vision --wait
```

## Verification (Keystone `0.6.0`, `2026-12-28`)

- **Serving contract (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`):** **6/6 core PASS** (`thinking_on`, `thinking_off` `19*21=399` PASS, `tool_call`, `json_schema`, `prefix_cache` `99.76%` cached with `28.27×` TTFT speedup, `28k` `long_context_retrieval` PASS) + **3/4 probes PASS** (`stop_clipping`, `branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **Multimodal PNG check:** Live `128×128` RGB PNG via `/v1/chat/completions` (`image_url` data URI, `--image-min-tokens 64 --image-max-tokens 8192`) passed with exact single-word answer (`"Green"`) and separated `reasoning_content`.
- **Text accuracy (identical `b068eecc` `UD-IQ3_S` checkpoint, [artifacts](../qwen4-35b-a3b-ud35-iq3s-24gib/bench/accuracy/)):** **119/140 (85.0%) MMLU-Pro-140**, **241/250 (96.4%) GSM8K**, **29/30 (96.7%) Tools**.
