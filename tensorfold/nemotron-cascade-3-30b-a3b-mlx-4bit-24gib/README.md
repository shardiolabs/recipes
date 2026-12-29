# Nemotron-Labs Cascade-3 30B-A3B MLX-4bit on TensorFold 1.4.7 (24 GiB tier)

**Fastest and lowest-VRAM 24 GiB engine** (`20.21 GiB` peak, `3.8 GiB` headroom on 24 GiB cards, `10.9 s` startup, `302 tok/s` C1, **`848 tok/s` C4**). Requires `--no-drafts` because Cascade-3 does not ship an `mtp-4bit.safetensors` drafter.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/tensorfold-nemotron-cascade-3-30b-a3b-mlx-4bit-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib
```

If you already have a compatible `tensorfold` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-tensorfold --path tensorfold
keystone bundle setup shardio-tensorfold/shardio/tensorfold-nemotron-cascade-3-30b-a3b-mlx-4bit-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.0` |
| Engine | TensorFold native `1.4.7` (`tensorfold-native`, CUDA SM120) |
| Checkpoint | [`dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`](https://huggingface.co/dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit) @ `5f78366d500edf7a00582cafe0f4f72897dfa239` (`16.57 GiB` 4-bit group-64 MLX affine, OpenMDW-1.1) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (SM120, 16 vCPUs, 141 GiB RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) |
| Target VRAM tier | **24 GiB** (`20.20 GiB` / `20,683 MiB` idle, **`20.21 GiB`** sampled peak) |
| Context & concurrency | `32,768` context (`--no-drafts`, native CUDA affine `nemotron_h` kernels) |
| Startup | `10.9 s` |
| Accuracy gate | GSM8K-250 `227/250` (`90.8%`, 13 trunc, 0 err), Tools-30 `25/30` (`83.3%`, 0 leaks) |
| Measured | `2026-12-20` |

## Quickstart

```bash
# 1. Register the engine
keystone engine add /path/to/tensorfold-1.4.7 --name tensorfold --approve-option=--no-drafts

# 2. Deploy and start
keystone deploy model --file tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib/deployment.yaml
keystone start deployment cascade3-tensorfold-24gib --wait

# 3. Verify inference through Keystone
KEY=$(awk '/^api_key:/ {print $2}' ~/.local/state/keystone/identity/credentials)
curl -sS http://127.0.0.1:8443/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"cascade3-tensorfold-24gib","messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}],"max_tokens":512,"temperature":0}'
```

## Measured Performance

Measured through Keystone `0.5.0` with `shardiolabs-bench 0.3.1` (`temperature=0`, `3` runs per context point at `128` output tokens; `3` rounds per concurrency level at `512` output tokens). Full data: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `0.5k` | **302** | 8,410 | 0.060 | 20.20 |
| `2k` | **302** | 20,144 | 0.101 | 20.20 |
| `8k` | **297** | 25,514 | 0.312 | 20.20 |
| `16k` | **292** | 25,505 | 0.626 | 20.21 |
| `30k` | **282** | 23,390 | 1.29 | 20.21 |

| Streams | Aggregate (tok/s) | Per stream (tok/s) | TTFT p50 (s) | TTFT p95 (s) | Peak VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| `C1` | **299** | 312 | 0.074 | 0.075 | 20.21 |
| `C2` | **536** | 276 | 0.066 | 0.152 | 20.21 |
| `C4` | **848** | 219 | 0.080 | 0.125 | 20.21 |

![Decode throughput vs context](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract (`6/6` PASS)

Verified `2026-12-20` through Keystone `0.5.0` with [verify_chat_contract.py](../../tools/chat-contract/) ([bench/contract.json](bench/contract.json)):

| Thinking on | Thinking off (`enable_thinking: false`) | Tool call | JSON schema | Prefix cache (`8k`) | Long-context retrieval |
|---|---|---|---|---|---|
| pass (`391`, `142` chars reasoning) | pass (`0` reasoning tok, `399`) | pass (`get_weather`) | pass | pass (**99.59%** cached, **6.85×** TTFT speedup) | pass at **29,693** tokens (`1.26 s` TTFT) |

See [comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000](../../comparisons/nemotron-cascade-3-30b-a3b-rtx-pro-6000/) for the full 14-recipe cross-tier and four-engine comparison.
