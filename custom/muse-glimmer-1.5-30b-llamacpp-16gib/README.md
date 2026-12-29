# Muse-Glimmer-1.5-30B Q4_K + DFlash-2 on llama.cpp (16 GiB Discrete GPU)

`16 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, ~29.6B dense hybrid SWA-2048/global transformer, Apache 2.0) on `llama.cpp` with **DFlash-2 speculative decoding**.

Placing `40/52` target layers + the `1.75 GiB` DFlash-2 drafter + `2 × 32k` hybrid `Q4_1`/`F16` KV cache on GPU (`-ngl 40 -ngld 999`) fits cleanly in **`14.11 GiB` idle / `14.18 GiB` peak VRAM** (under Keystone's `14.72 GiB` 8% reserve on a 16 GiB GPU) and sustains **`35.2–28.2 tok/s`** across `0.5k–30k` context (`1,018–1,881 tok/s` prefill, **`16.1 s` TTFT at 30k**) with **`6/6` serving contract PASS**. Keeping the small DFlash-2 drafter on GPU instead of adding 5–7 more target layers doubles decode speed (**`2.04×`** in matched probes: `18.76` vs `9.21 tok/s`).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/custom-muse-glimmer-1.5-30b-llamacpp-16gib`) marked `outside_keystone`: Uses a custom Keystone engine adapter (register via manifest.yaml and `keystone engine add --custom`); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-custom --path custom
keystone bundle show shardio-custom/shardio/custom-muse-glimmer-1.5-30b-llamacpp-16gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (`custom_engine` profile running `llama-server` directly) |
| Engine | `llama.cpp` `b4db4ebf8` (merged PR `#35153`) + PR `#35154` (`0823873f46`, hybrid `--cache-type-k-swa` / `--cache-type-v-swa`), built with `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON` |
| Checkpoint & Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (Apache 2.0): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.61 GiB`, SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.75 GiB`, SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`) |
| Hardware measured | Projected 16 GiB discrete fit + `16 GB` system RAM (measured on 1× NVIDIA RTX 5090 32 GB, 28 vCPUs, 94 GB RAM; `14.11 GiB` idle / `14.18 GiB` peak VRAM) |
| Offload split | `-ngl 40 -ngld 999 -t 24` (`40/52` target layers + full DFlash-2 drafter + KV on GPU; `12/52` layers in host RAM) |
| Context & concurrency | `2 × 32,768` (`65,536` total KV, `--no-kv-unified`, `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`, `--flash-attn on`) |
| Measured | `2026-12-19` |

> [!TIP]
> **CPU thread pinning (`-t`):** Pinning `-t 24` on the 28-vCPU container lifted 16 GiB decode speed **`3.1×`** (from `8.8–13.9 tok/s` at default `112` threads to **`27.4–35.2 tok/s`**) and cut `30k` TTFT from `41.7 s` to `16.1 s`. Adjust `-t` in [manifest.yaml](manifest.yaml) to your host's physical core count.
>
> **Tool-calling parser fix (`llama.cpp` PR `#35283`):** At `b4db4ebf8`, `common/chat.cpp` routes Muse-Glimmer 1.5 (`to=commentary`) to `muse-spark.cpp`, causing HTTP 500 `unparsed peg-native output` failures on multi-turn tool histories (`#35250`, `#35402`). Cherry-pick `5e6424ef90` (PR `#35283`) onto the `b4db4ebf8` + `#35154` build for reliable tool calling; if corrupted placeholder arguments appear under DFlash-2 (`#35393`), A/B test `--spec-draft-n-max 6` or without `--model-draft`.

## Quickstart

```bash
keystone engine add --custom /path/to/llama.cpp/build/bin/llama-server \
  --name llamacpp-muse-16gib \
  --manifest custom/muse-glimmer-1.5-30b-llamacpp-16gib/manifest.yaml --yes

keystone deploy model \
  --file custom/muse-glimmer-1.5-30b-llamacpp-16gib/deployment.yaml --activate --wait

curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)" \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-15-30b-llamacpp-16gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"reasoning_effort":"low","temperature":0}'
```

## Measured Performance & Serving Contract

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `2` runs per context point, `128` output tokens; `C1–C2`, `2` rounds, `256` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **35.2** | 1,018 | 0.482 | 14.2 |
| `2k` | **29.6** | 1,513 | 1.34 | 14.2 |
| `8k` | **28.6** | 1,803 | 4.47 | 14.2 |
| `16k` | **27.4** | 1,853 | 8.71 | 14.2 |
| `30k` | **28.2** | 1,881 | 16.1 | 14.2 |

- **Concurrency (256-tok):** `C1` **`35.9 tok/s`** median (`41.9 tok/s` peak, `16.2%` draft acceptance) · `C2` **`35.3 tok/s`** aggregate (`18.5 tok/s/stream`, `14.3%` acceptance).
- **Startup:** `7 s` cold start to ready (`14,452 MiB` / `14.11 GiB` idle VRAM, `14.18 GiB` max sampled VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`99.12%`** hit rate, **`3.48×`** TTFT speedup), and `28k` needle retrieval (**PASS**, `15.0 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the full 8–32 GiB tier ladder.
