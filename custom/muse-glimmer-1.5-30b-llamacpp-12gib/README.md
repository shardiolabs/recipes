# Muse-Glimmer-1.5-30B Q4_K + DFlash-2 on llama.cpp (12 GiB Discrete GPU)

`12 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, ~29.6B dense hybrid SWA-2048/global transformer, Apache 2.0) on `llama.cpp` with **DFlash-2 speculative decoding**.

Keeping `28/52` target layers + the `1.75 GiB` DFlash-2 drafter + `2 × 32k` hybrid `Q4_1`/`F16` KV cache resident on GPU (`-ngl 28 -ngld 999`) fits in **`10.97 GiB` idle / `11.52 GiB` peak VRAM** (`11,230 MiB` idle, within Keystone's `11.04 GiB` 8% reserve on a 12 GiB card) and delivers **`15.5–14.4 tok/s`** across `0.5k–30k` context (**`2.19×` faster** than plain layer offload without DFlash-2, `9.20` vs `4.21 tok/s` in matched probes) with **`6/6` serving contract PASS**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/custom-muse-glimmer-1.5-30b-llamacpp-12gib`) marked `outside_keystone`: Uses a custom Keystone engine adapter (register via manifest.yaml and `keystone engine add --custom`); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-custom --path custom
keystone bundle show shardio-custom/shardio/custom-muse-glimmer-1.5-30b-llamacpp-12gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` (`custom_engine` profile running `llama-server` directly) |
| Engine | `llama.cpp` `b4db4ebf8` (merged PR `#35153`) + PR `#35154` (`0823873f46`, hybrid `--cache-type-k-swa` / `--cache-type-v-swa`), built with `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON` |
| Checkpoint & Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (Apache 2.0): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.61 GiB`, SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.75 GiB`, SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`) |
| Hardware measured | Projected 12 GiB discrete fit + `16–32 GB` system RAM (measured on 1× NVIDIA RTX 5090 32 GB, 28 vCPUs, 94 GB RAM; `10.97 GiB` idle / `11.52 GiB` peak VRAM) |
| Offload split | `-ngl 28 -ngld 999 -t 24` (`28/52` target layers + full DFlash-2 drafter + KV on GPU; `24/52` layers in host RAM) |
| Context & concurrency | `2 × 32,768` (`65,536` total KV, `--no-kv-unified`, `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`, `--flash-attn on`) |
| Measured | `2026-12-19` |

> [!TIP]
> **CPU thread pinning (`-t`):** On this 28-vCPU container running on a 224-thread host, pinning `-t 24` improved 12 GiB decode throughput by **`2.9×`** (from `3.7–6.5 tok/s` at default `112` threads to **`13.2–15.5 tok/s`**) and cut `30k` TTFT from `67.4 s` to `27.6 s`. Set `-t` in [manifest.yaml](manifest.yaml) to match your host's physical cores.
>
> **Tool-calling parser fix (`llama.cpp` PR `#35283`):** At `b4db4ebf8`, `common/chat.cpp` routes Muse-Glimmer 1.5 (`to=commentary`) to `muse-spark.cpp`, causing HTTP 500 `unparsed peg-native output` failures on multi-turn tool histories (`#35250`, `#35402`). Cherry-pick `5e6424ef90` (PR `#35283`) onto the `b4db4ebf8` + `#35154` build for reliable tool calling; if corrupted placeholder arguments appear under DFlash-2 (`#35393`), A/B test `--spec-draft-n-max 6` or without `--model-draft`.

## Quickstart

```bash
keystone engine add --custom /path/to/llama.cpp/build/bin/llama-server \
  --name llamacpp-muse-12gib \
  --manifest custom/muse-glimmer-1.5-30b-llamacpp-12gib/manifest.yaml --yes

keystone deploy model \
  --file custom/muse-glimmer-1.5-30b-llamacpp-12gib/deployment.yaml --activate --wait

curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)" \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-15-30b-llamacpp-12gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"reasoning_effort":"low","temperature":0}'
```

## Measured Performance & Serving Contract

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0.0`, `reasoning_effort=low`, `2` runs per context point, `128` output tokens; `C1–C2`, `2` rounds, `256` output tokens). Full data in [bench/summary.md](bench/summary.md) and [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **15.5** | 573 | 0.856 | 11.0 |
| `2k` | **14.9** | 873 | 2.32 | 11.0 |
| `8k` | **13.2** | 1,037 | 7.78 | 11.0 |
| `16k` | **13.6** | 1,083 | 14.9 | 11.0 |
| `30k` | **14.4** | 1,094 | 27.6 | 11.3 |

- **Concurrency (256-tok):** `C1` **`19.9 tok/s`** median (`24.5 tok/s` peak, `19.1%` draft acceptance) · `C2` **`15.4 tok/s`** aggregate (`8.23 tok/s/stream`, `12.9%` acceptance).
- **Startup:** `7 s` cold start to ready (`11,230 MiB` / `10.97 GiB` idle VRAM, `11.52 GiB` max sampled VRAM).
- **Serving contract (`6/6` PASS — [bench/contract.json](bench/contract.json)):** `thinking_on` (`391`), `thinking_off` via `reasoning_effort: low` (`399`), `tool_call` (`get_weather`), `json_schema`, `prefix_cache` (**`99.12%`** hit rate, **`3.30×`** TTFT speedup), and `28k` needle retrieval (**PASS**, `25.2 s` TTFT).

![Decode throughput vs context](bench/charts/context-decode_tps.png)

See [comparisons/muse-glimmer-1.5-30b-tiers-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tiers-rtx5090/) for the full 8–32 GiB tier ladder.
