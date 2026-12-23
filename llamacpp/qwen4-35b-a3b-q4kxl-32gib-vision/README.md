# Qwen4-35B-A3B UD-Q4_K_XL Vision (`llama.cpp`, 32 GiB)

Measured multimodal recipe pairing `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (`1×131k` `Q8_0` KV) with its pinned BF16 vision projector (`mmproj-BF16.gguf`, 902,822,144 bytes / 861 MiB / 0.84 GiB) at revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b`.

## Hardware & environment

- **Target tier:** 32 GiB discrete GPUs (e.g. RTX 5090 / RTX PRO 4500, default Keystone managed ceiling `~29.30 GiB`) + 16 GiB host RAM reservation (`10.73 GiB` PLE shard in host RAM via `--override-tensor per_layer_token_embd.weight=CPU`)
- **Measured on:** 1× NVIDIA A100-SXM4-80GB (`81,920 MiB`, driver `610.57.04`)
- **Keystone:** `0.5.6` (`--model-sources disabled`, offline startup verified)
- **Engine:** `llama.cpp` `1.2.0-dev` (commit `7e99755`)
- **Measured:** `2026-12-23`

## Pinned files

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Commands

```bash
keystone engine add <llama.cpp>/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-q4kxl-32gib-vision/deployment.yaml --activate --wait
keystone status deployment qwen4-35b-a3b-32gib-vision
```

## Measured results (through Keystone `0.5.6`)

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
