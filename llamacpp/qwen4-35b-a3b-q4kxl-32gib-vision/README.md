# Qwen4-35B-A3B Unsloth Dynamic 3.5 UD-Q4_K_XL Vision (`llama.cpp`, 32 GiB)

Measured multimodal recipe pairing `unsloth/Qwen4-35B-A3B-GGUF` **Unsloth Dynamic 3.5 `UD-Q4_K_XL`** (`1×131k` `Q8_0` KV) with its pinned BF16 vision projector (`mmproj-BF16.gguf`, 902,822,144 bytes / 861 MiB / 0.84 GiB) at revision `b068eeccbecff93347583944ec4d42bca763b8ce` (upgraded `2026-12-28` from `400b9113d44de8dfb8541a690aebbeaf8f597d3b`).

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-q4kxl-32gib-vision`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-q4kxl-32gib-vision
```

## Hardware & environment

- **Target tier:** 32 GiB discrete GPUs (e.g. RTX 5090 / RTX PRO 4500, default Keystone managed ceiling `~29.30 GiB`) + 16 GiB host RAM reservation (`10.73 GiB` PLE shard in host RAM via `--override-tensor per_layer_token_embd.weight=CPU`)
- **Measured on:** 1× NVIDIA A100-SXM4-80GB (`81,920 MiB`, initial `400b9113` 4K VRAM & `smart_resize` parity `2026-12-23`) + 1× NVIDIA GB10 128 GB (UD3.5 `b068eecc` contract, vision check, `shardiolabs-bench`, and accuracy `2026-12-28`)
- **Keystone:** `0.6.0` (UD3.5 `b068eecc`) / `0.5.6` (initial A100 4K VRAM sweep)
- **Engine:** `llama.cpp` `1.2.0-dev` (commit `e251ff1` / `7e99755`)
- **Measured:** `2026-12-28` (UD3.5 `b068eecc` upgrade) / `2026-12-23` (A100 4K `smart_resize` parity)

## Pinned files

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 25,096,552,544 | `a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce` |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Commands

```bash
keystone engine add <llama.cpp>/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision/deployment.yaml --activate --wait
keystone status deployment qwen4-35b-a3b-32gib-vision
```

## UD3.5 (`b068eecc`) verification & accuracy (Keystone `0.6.0`, `2026-12-28`)

- **Projected discrete 32 GiB VRAM:** UD3.5 shard 1 adds `+0.35 GiB` (`23.37` vs. `23.02 GiB`) over the A100-measured `27.02 GiB` 4K peak → **`~27.37 GiB` projected peak**, remaining cleanly inside `resources: {gpu: 28GiB, ram: 16GiB}` (`1.93 GiB` below Keystone's default discrete 32 GB `~29.30 GiB` ceiling).
- **Serving contract (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`):** **6/6 core PASS** + **3/4 probes PASS** (`branched_prefix_replay` `exact_match: true`, `long_context_coherence` `unique_4gram_ratio: 1.0`). Raw: [bench/contract/deployment.json](bench/contract/deployment.json).
- **Live PNG vision check:** `128×128` RGB PNG via `/v1/chat/completions` returned `"Blue"` with separated `reasoning_content`.
- **GB10 `shardiolabs-bench 0.3.2` (`0.5k–30k`, `1×131k`):** `55.2 / 54.2 / 54.1 / 53.0 / 53.8 tok/s` (`55.8` C1 agg). Raw: [bench/summary.md](bench/summary.md) · [bench/results.json](bench/results.json).
- **Accuracy (`temperature: 0`, `max_tokens: 4096`):** **114/140 (81.4%) MMLU-Pro-140** (`11` truncated, `mean 1,072.7` tok, [mmlu_pro.json](bench/accuracy/mmlu_pro.json)), **243/250 (97.2%) GSM8K** (`0` truncated, [gsm8k.json](bench/accuracy/gsm8k.json)), **29/30 (96.7%) Tools** ([tools.json](bench/accuracy/tools.json)).

## Baseline A100 4K VRAM & visual parity (Keystone `0.5.6`, `400b9113`)

- **VRAM:** `27,375 MiB` (`26.73 GiB`) loaded idle; **`27,667 MiB` (`27.02 GiB`) peak** during `3840×2160` (4K) image prefill — fits within `resources: {gpu: 28GiB, ram: 16GiB}` (`2.28 GiB` below Keystone's default discrete 32 GB `~29.30 GiB` managed ceiling).
- **Streaming (`512×512` PNG, C1 on A100):** **TTFT `469.3 ms`**, **decode `63.34 tok/s`** (`34` completion tokens in `1,006.1 ms`; `78.13 tok/s` / `410.4 ms` TTFT on an earlier warm run).
- **Visual checks (all PASS):**
  - Contrasting solid colors with identical prompt text: `red` vs `blue`
  - Contrasting 4-digit OCR images with identical prompt text: `4271` (`4271`) vs `8934` (`8834`) / `7352` (`7342`) — distinct per-image visual readout
  - Multi-image order reversal: `[red, blue]` → `red, blue`; `[blue, red]` → `blue, red`
  - Mixed multi-turn history (image turn → assistant → text follow-up): `4271`
  - Tool calling on image turn (`record_color`): emitted valid `{"color":"red"}` tool call
  - Log/state privacy check: `0` matches for base64 image payload in Keystone logs and state directory

### Visual token parity (`--image-min-tokens 64 --image-max-tokens 8192`)

Measured against a `30`-token text-only baseline (`Reply with one word: OK.`). Setting `--image-min-tokens 64` and `--image-max-tokens 8192` aligns `llama-server`'s `mtmd` resizer exactly with `Qwen2VLImageProcessorFast` `smart_resize` (`(h_bar // 32) * (w_bar // 32)`), plus the 2 template delimiters (`<|vision_start|>` and `<|vision_end|>`) across every regime:

| Resolution | Expected `smart_resize` slots | Engine `prompt_tokens` | Delta over baseline (`30`) | Delimiter overhead | E2E (ms) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `100×100` | 64 | 96 | 66 | +2 | 254.1 | 27,407 |
| `256×256` | 64 | 96 | 66 | +2 | 246.9 | 27,407 |
| `512×512` | 256 | 288 | 258 | +2 | 437.6 | 27,409 |
| `1920×1080` | 2,040 | 2,072 | 2,042 | +2 | 2,636.4 | 27,467 |
| `3840×2160` | 8,160 | 8,192 | 8,162 | +2 | 15,256.1 | 27,667 |
