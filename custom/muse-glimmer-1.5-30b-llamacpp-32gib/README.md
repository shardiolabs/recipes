# Muse-Glimmer-1.5-30B Q4_K + Vision + DFlash-2 on llama.cpp (32 GiB Discrete GPU)

All-GPU, **multimodal** `32 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, ~29.6B dense hybrid SWA-2048/global transformer + ViT-G/14 vision encoder, Apache 2.0) on `llama.cpp` with **DFlash-2 speculative decoding** and **unquantized `F16` KV cache**.

Because Muse-Glimmer-1.5's hybrid `39 SWA-2048 / 13 global` architecture (`32Q / 2KV`) needs only `~0.48 GiB` per `32k` slot even in unquantized `F16`, this 32 GiB recipe hosts all `52/52` target layers (`14.61 GiB`), the `1.75 GiB` DFlash-2 drafter, the `1.55 GiB` `mmproj` vision encoder, and **`8 × 32k` (`262,144` total KV tokens) in full `F16` precision** inside **`24.33 GiB` idle / `24.36 GiB` peak VRAM**. It boots in **`8 s`**, sustains **`184–153 tok/s`** across `0.5k–30k` context (`301 tok/s` aggregate at `C8`), and passes **`6/6` serving contract checks**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/custom-muse-glimmer-1.5-30b-llamacpp-32gib`) marked `outside_keystone`: Uses a custom Keystone engine adapter (register via manifest.yaml and `keystone engine add --custom`); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-custom --path custom
keystone bundle show shardio-custom/shardio/custom-muse-glimmer-1.5-30b-llamacpp-32gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (`custom_engine` profile running `llama-server` directly) |
| Engine | `llama.cpp` `b4db4ebf8` (merged PR `#35153` vision/video) + PR `#35154` (`0823873f46`), built with `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON` |
| Checkpoint, Vision & Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (Apache 2.0): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.61 GiB`, SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`), `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.75 GiB`, SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`), `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.55 GiB`, SHA-256 `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`) |
| Hardware measured | 1× NVIDIA GeForce RTX 5090 `32 GB` (`24.33 GiB` idle / `24.36 GiB` peak VRAM) |
| Offload & KV | `-ngl 999 -ngld 999`, `8 × 32,768` (`262,144` total KV, `--no-kv-unified`, full `F16` KV cache, `--flash-attn on`) |
| Measured | `2026-12-19` |

> [!IMPORTANT]
> **Tool-calling parser fix (`llama.cpp` PR `#35283`):** At `b4db4ebf8`, `common/chat.cpp` routes templates containing `to=commentary` (added in Muse-Glimmer 1.5) to `muse-spark.cpp`, causing HTTP 500 `unparsed peg-native output` failures on multi-turn tool histories and consecutive tool calls (`llama.cpp` `#35250`, `#35402`). Cherry-pick commit `5e6424ef90` (PR `#35283`, unified token-aware `common/parsers/muse.cpp`) onto the `b4db4ebf8` + `#35154` build for reliable tool calling. If you observe corrupted placeholder tool arguments under multi-turn coding sessions (`llama.cpp` `#35393`), test lowering `--spec-draft-n-max` (e.g. `6`) or A/B testing without `--model-draft`, and validate with `tools/chat-contract/verify_chat_contract.py --tool-probes`.

## Quickstart

```bash
keystone engine add --custom /path/to/llama.cpp/build/bin/llama-server \
  --name llamacpp-muse-32gib \
  --manifest custom/muse-glimmer-1.5-30b-llamacpp-32gib/manifest.yaml --yes

keystone deploy model \
  --file custom/muse-glimmer-1.5-30b-llamacpp-32gib/deployment.yaml --activate --wait

curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)" \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-15-30b-llamacpp-32gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"reasoning_effort":"low","temperature":0}'
```

## Measured Performance & Serving Contract

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `3` runs per context point, `128` output tokens; `C1–C8`, `3` rounds, `512` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **184** | 2,498 | 0.200 | 24.4 |
| `2k` | **173** | 3,281 | 0.612 | 24.4 |
| `8k` | **152** | 3,952 | 2.05 | 24.4 |
| `16k` | **155** | 4,181 | 3.83 | 24.4 |
| `30k` | **153** | 4,066 | 7.26 | 24.4 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | Draft acc (%) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **166** | 175 | 0.150 | 14.6% | 24.4 |
| `C2` | **272** | 148 | 0.179 | 15.9% | 24.4 |
| `C4` | **193** | 53.6 | 0.267 | 14.9% | 24.4 |
| `C8` | **301** *(peak 306)* | 46.4 | 0.298 | 14.8% | 24.4 |

- **Startup:** `8 s` cold start to ready (`24,910 MiB` / `24.33 GiB` idle VRAM, `24.36 GiB` max sampled VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`99.12%`** hit rate, **`2.98×`** TTFT speedup), and `28k` needle retrieval (**PASS**, `6.64 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)
![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the 32 GiB head-to-head against SGLang and vLLM.
