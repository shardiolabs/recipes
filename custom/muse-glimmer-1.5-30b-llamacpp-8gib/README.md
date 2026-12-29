# Muse-Glimmer-1.5-30B Q4_K + DFlash-2 on llama.cpp (8 GiB Discrete GPU)

`8 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, ~29.6B dense hybrid SWA-2048/global transformer, Apache 2.0) on `llama.cpp` with **DFlash-2 speculative decoding**.

Because **39 of 52 layers use a 2,048-token sliding window** and GQA is `32Q / 2KV` (`head_dim=128`), a `32k` hybrid KV cache (`Q4_1` global + `F16` SWA) consumes only `~0.20 GiB`. Pinning the **`1.75 GiB` DFlash-2 drafter on GPU (`-ngld 999`)** while keeping `14/52` target layers on GPU (`-ngl 14`) and `38/52` in host RAM fits in **`7.20 GiB` idle / `7.76 GiB` peak VRAM** and batches 16 verification tokens per CPU layer pass — delivering **`10.4–9.31 tok/s`** across `0.5k–30k` context (**`2.70×` faster** than plain layer offload without DFlash-2, `6.66` vs `2.47 tok/s` in matched probes) and passing **`6/6` serving contract checks** (including `28k` needle retrieval).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/custom-muse-glimmer-1.5-30b-llamacpp-8gib`) marked `outside_keystone`: Uses a custom Keystone engine adapter (register via manifest.yaml and `keystone engine add --custom`); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-custom --path custom
keystone bundle show shardio-custom/shardio/custom-muse-glimmer-1.5-30b-llamacpp-8gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (`custom_engine` profile running `llama-server` directly) |
| Engine | `llama.cpp` `b4db4ebf8` (merged PR `#35153`) + PR `#35154` (`0823873f46`, hybrid `--cache-type-k-swa` / `--cache-type-v-swa`), built with `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON` |
| Checkpoint & Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (Apache 2.0): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.61 GiB`, SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.75 GiB`, SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`) |
| Hardware measured | Projected 8 GiB discrete fit + `24–32 GB` system RAM (measured on 1× NVIDIA RTX 5090 32 GB, 28 vCPUs, 94 GB RAM; `7.20 GiB` idle / `7.76 GiB` peak VRAM) |
| Offload split | `-ngl 14 -ngld 999 -t 24` (`14/52` target layers + full DFlash-2 drafter + KV on GPU; `38/52` layers in host RAM) |
| Context & concurrency | `1 × 32,768` (`--no-kv-unified`, `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`, `--flash-attn on`) |
| Measured | `2026-12-19` |

> [!TIP]
> **CPU thread count (`-t`) matters on partially offloaded tiers.** `manifest.yaml` sets `-t 24` for the 28-vCPU benchmark host. On containers or multi-socket hosts where `llama-server` sees more host threads than its cgroup CPU quota, leaving `-t` unset causes severe thread contention (up to `3×` slower decode). Set `-t` to your physical CPU core count (or cgroup vCPU quota).
>
> **Tool-calling parser fix (`llama.cpp` PR `#35283`):** At `b4db4ebf8`, `common/chat.cpp` routes Muse-Glimmer 1.5 (`to=commentary`) to `muse-spark.cpp`, causing HTTP 500 `unparsed peg-native output` failures on multi-turn tool histories (`#35250`, `#35402`). Cherry-pick `5e6424ef90` (PR `#35283`) onto the `b4db4ebf8` + `#35154` build for reliable tool calling; if corrupted placeholder arguments appear under DFlash-2 (`#35393`), A/B test `--spec-draft-n-max 6` or without `--model-draft`.

## Quickstart

```bash
# 1. Register llama-server with the 8 GiB manifest
keystone engine add --custom /path/to/llama.cpp/build/bin/llama-server \
  --name llamacpp-muse-8gib \
  --manifest custom/muse-glimmer-1.5-30b-llamacpp-8gib/manifest.yaml --yes

# 2. Deploy (downloads and verifies both pinned GGUFs from Hugging Face)
keystone deploy model \
  --file custom/muse-glimmer-1.5-30b-llamacpp-8gib/deployment.yaml --activate --wait

# 3. Verify inference through Keystone
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)" \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-15-30b-llamacpp-8gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"reasoning_effort":"low","temperature":0}'
```

## Measured Performance & Serving Contract

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `2` runs per context point, `128` output tokens; `C1`, `2` rounds, `256` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **10.4** | 448 | 1.09 | 7.27 |
| `2k` | **11.4** | 702 | 2.89 | 7.27 |
| `8k` | **9.84** | 849 | 9.50 | 7.52 |
| `16k` | **9.74** | 873 | 18.5 | 7.27 |
| `30k` | **9.31** | 801 | 37.8 | 7.27 |

- **Concurrency (`C1`, 256-tok):** **`12.3 tok/s`** median (`15.2 tok/s` peak round, `15.6%` DFlash-2 per-position acceptance across 15 draft positions).
- **Startup:** `7 s` cold start to ready (`7,368 MiB` / `7.20 GiB` idle VRAM, `7.76 GiB` max sampled VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`99.12%`** hit rate, **`3.60×`** TTFT speedup), and `28k` needle retrieval (**PASS**, `31.8 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the full 8–32 GiB tier ladder and plain-vs-DFlash-2 ablation.
