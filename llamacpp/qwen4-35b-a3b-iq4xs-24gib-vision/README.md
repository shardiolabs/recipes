# Qwen4-35B-A3B UD-IQ4_XS Vision (`llama.cpp`, 24 GiB)

Draft vision recipe pairing `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` with its pinned BF16 multimodal projector (`mmproj-BF16.gguf`, 902,822,144 bytes / 861 MiB / 0.84 GiB) at revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b`.

## Status

**Draft — awaiting hardware measurement.** No benchmark or peak-memory figure is claimed here yet.

## What differs from `llamacpp/qwen4-35b-a3b-iq4xs-24gib`

- Pins `mmproj-BF16.gguf` in `model.source.files` and sets `engine_config.llamacpp.mmproj_file: mmproj-BF16.gguf` (rendered by Keystone as `--mmproj <checkpoint>/mmproj-BF16.gguf`).
- Adds `--image-min-tokens 64` and `--image-max-tokens 8192` so `llama-server`'s `mtmd` resizer matches upstream `Qwen2VLImageProcessorFast` (`shortest_edge = 65,536` px = 64 tokens; `patch_size = 16`, `spatial_merge_size = 2`, 1,024 px/token) instead of falling back to `mtmd`'s defaults (8 min / 2,116 max when GGUF omits pixel bounds), while bounding visual tokens to half the 16k slot context.
- Sets `resources: {gpu: 22GiB, ram: 16GiB}` (clearing Keystone's default ~22.07 GiB discrete 24 GB managed limit), `timeouts: {initialize: 600s}`, and starts at `max_concurrent_requests: 1` until peak VRAM with the ViT warmup buffer is measured.

## Hardware validation checklist

1. Deploy through Keystone (`keystone deploy model --file llamacpp/qwen4-35b-a3b-iq4xs-24gib-vision/deployment.yaml --activate --wait`) and confirm offline startup.
2. Send two contradictory base64 PNG/JPEG images with identical user text and confirm the answers differ and match the pixels.
3. Compare engine `prompt_tokens` against `Qwen2VLImageProcessorFast` `smart_resize` (`(h_bar // 32) * (w_bar // 32)`) across all three regimes: `< 64` tokens (`128x128` -> 64), mid-range (`512x512` -> 256, `1080x1920` -> 2,040), and `> 2,116` tokens (`2048x1536` -> 3,072, `2048x2048` -> 4,096).
4. Record peak VRAM, TTFT, decode tok/s, and safe concurrency before indexing in the root `README.md`.
