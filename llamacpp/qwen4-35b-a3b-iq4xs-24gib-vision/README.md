# Qwen4-35B-A3B UD-IQ4_XS Vision (`llama.cpp`, 24 GiB)

Measured multimodal recipe pairing `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` with its pinned BF16 vision projector (`mmproj-BF16.gguf`, 902,822,144 bytes / 861 MiB / 0.84 GiB) at revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b`.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-iq4xs-24gib-vision`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-iq4xs-24gib-vision
```

## Hardware & environment

- **Hardware:** 1× NVIDIA GeForce RTX 3090 24 GB (`24,576 MiB`, driver `615.71.09`) + 16 GiB host RAM reservation (10.73 GiB PLE shard offloaded to CPU via `--override-tensor per_layer_token_embd.weight=CPU`)
- **Keystone:** `0.5.6` (`--model-sources disabled`, offline startup verified)
- **Engine:** `llama.cpp` `1.2.0-dev` (commit `7e99755`)
- **Measured:** `2026-12-22`

## Pinned files

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Commands

```bash
keystone engine add <llama.cpp>/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision/deployment.yaml --activate --wait
keystone status deployment qwen4-35b-a3b-24gib-vision
```

## Measured results (through Keystone `0.5.6`)

- **VRAM:** `21,314 MiB` (`20.81 GiB`) loaded idle; **`21,606 MiB` (`21.10 GiB`) peak** during `3840×2160` (4K) image prefill — fits within `resources: {gpu: 22GiB, ram: 16GiB}` (clearing Keystone's default discrete 24 GB ~22.07 GiB managed ceiling).
- **Streaming (`512×512` PNG, C1):** **TTFT `355.3 ms`**, **decode `122.14 tok/s`** (`34` completion tokens in `633.7 ms`).
- **Visual checks (all PASS):**
  - Contrasting solid colors with identical prompt text: `red` vs `blue`
  - Contrasting 4-digit OCR images with identical prompt text: `4271` vs `8934`
  - Multi-image order reversal: `[red, blue]` → `red, blue`; `[blue, red]` → `blue, red`
  - Mixed multi-turn history (image turn → assistant → text follow-up): `4271`
  - Tool calling on image turn (`record_color`): emitted valid `{"color":"red"}` tool call
  - Log/state privacy check: `0` matches for base64 image payload in Keystone logs and state directory

### Visual token parity (`--image-min-tokens 64 --image-max-tokens 8192`)

Measured against a `30`-token text-only baseline (`Reply with one word: OK.`). Setting `--image-min-tokens 64` and `--image-max-tokens 8192` aligns `llama-server`'s `mtmd` resizer exactly with `Qwen2VLImageProcessorFast` `smart_resize` (`(h_bar // 32) * (w_bar // 32)`), plus the 2 template delimiters (`<|vision_start|>` and `<|vision_end|>`) across every regime:

| Resolution | Expected `smart_resize` slots | Engine `prompt_tokens` | Delta over baseline (`30`) | Delimiter overhead | E2E (ms) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `100×100` | 64 | 96 | 66 | +2 | 240.1 | 21,344 |
| `256×256` | 64 | 96 | 66 | +2 | 361.7 | 21,344 |
| `512×512` | 256 | 288 | 258 | +2 | 410.8 | 21,348 |
| `1920×1080` | 2,040 | 2,072 | 2,042 | +2 | 1,327.6 | 21,406 |
| `3840×2160` | 8,160 | 8,192 | 8,162 | +2 | 6,904.0 | 21,606 |
