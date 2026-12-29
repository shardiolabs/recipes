# Qwen4-35B-A3B UD-Q8_K_XL Vision (`llama.cpp`, 48 GiB)

Measured multimodal recipe pairing near-lossless `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q8_K_XL` (`1×262k` full native context, `Q8_0` KV) with its pinned BF16 vision projector (`mmproj-BF16.gguf`, 902,822,144 bytes / 861 MiB / 0.84 GiB) at revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b`.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-q8kxl-48gib-vision`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-q8kxl-48gib-vision
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-q8kxl-48gib-vision/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-q8kxl-48gib-vision
```

## Hardware & environment

- **Target tier:** 48 GiB discrete GPUs (e.g. RTX 6000 Ada / L40S / A6000, default Keystone managed ceiling `~44.15 GiB`) + 24 GiB host RAM reservation (`20.27 GiB` PLE shard in host RAM via `--override-tensor per_layer_token_embd.weight=CPU`)
- **Measured on:** 1× NVIDIA A100-SXM4-80GB (`81,920 MiB`, driver `610.57.04`)
- **Keystone:** `0.5.6` (`--model-sources disabled`, offline startup verified)
- **Engine:** `llama.cpp` `1.2.0-dev` (commit `7e99755`)
- **Measured:** `2026-12-23`

## Pinned files

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8` |
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Commands

```bash
keystone engine add <llama.cpp>/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-q8kxl-48gib-vision/deployment.yaml --activate --wait
keystone status deployment qwen4-35b-a3b-48gib-vision
```

## Measured results (through Keystone `0.5.6`)

- **VRAM:** `43,053 MiB` (`42.04 GiB`) loaded idle; **`43,345 MiB` (`42.33 GiB`) peak** during `3840×2160` (4K) image prefill — fits within `resources: {gpu: 43GiB, ram: 24GiB}` (`1.82 GiB` below Keystone's default discrete 48 GB `~44.15 GiB` managed ceiling).
- **Streaming (`512×512` PNG, C1 on A100):** **TTFT `497.3 ms`**, **decode `46.44 tok/s`** (`34` completion tokens in `1,229.5 ms`; `57.00 tok/s` / `409.9 ms` TTFT on an earlier warm run).
- **Visual checks (all PASS):**
  - Contrasting solid colors with identical prompt text: `red` vs `blue`
  - Contrasting 4-digit OCR images with identical prompt text: `4271` → `4271`, `7352` → `7352` (exact match on both)
  - Multi-image order reversal: `[red, blue]` → `red, blue`; `[blue, red]` → `blue, red`
  - Mixed multi-turn history (image turn → assistant → text follow-up): `4271`
  - Tool calling on image turn (`record_color`): emitted valid `{"color":"red"}` tool call
  - Log/state privacy check: `0` matches for base64 image payload in Keystone logs and state directory

### Visual token parity (`--image-min-tokens 64 --image-max-tokens 8192`)

Measured against a `30`-token text-only baseline (`Reply with one word: OK.`). Setting `--image-min-tokens 64` and `--image-max-tokens 8192` aligns `llama-server`'s `mtmd` resizer exactly with `Qwen2VLImageProcessorFast` `smart_resize` (`(h_bar // 32) * (w_bar // 32)`), plus the 2 template delimiters (`<|vision_start|>` and `<|vision_end|>`) across every regime:

| Resolution | Expected `smart_resize` slots | Engine `prompt_tokens` | Delta over baseline (`30`) | Delimiter overhead | E2E (ms) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `100×100` | 64 | 96 | 66 | +2 | 275.7 | 43,085 |
| `256×256` | 64 | 96 | 66 | +2 | 260.9 | 43,085 |
| `512×512` | 256 | 288 | 258 | +2 | 451.5 | 43,087 |
| `1920×1080` | 2,040 | 2,072 | 2,042 | +2 | 2,631.8 | 43,145 |
| `3840×2160` | 8,160 | 8,192 | 8,162 | +2 | 15,280.1 | 43,345 |
