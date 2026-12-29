# LFM2.5-24B-A2B Q8_0 on llama.cpp, 32 GiB (4×32k)

Measured on one discrete NVIDIA RTX PRO 4500 Blackwell (32 GiB VRAM) with `llama.cpp` `1.2.0-dev` (`b13560`). Plain `Q8_0` holds **165 → 139 tok/s** across 0.5k–32k context with **169.2 tok/s** single-stream mixed decode, **268.2 tok/s** aggregate at `C4`, **99.64%** prefix-cache hit rate, and **6.5 GiB** VRAM headroom (`26.07 GiB` peak).

| | |
|---|---|
| Test hardware | 1x NVIDIA RTX PRO 4500 Blackwell, compute capability 12.0, 32 GiB VRAM (`32,623 MiB`), x86_64 |
| System | Ubuntu 24.04, NVIDIA driver `595.112.07`, CUDA `13.2` |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev`, build `b13560` (`336d4593b`), CUDA 12.8 |
| Model | [`LiquidAI/LFM2.5-24B-A2B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) at `d790f111166905bfb36a81e12a403701ac23a1ca`, `LFM2.5-24B-A2B-Q8_0.gguf` (`23.74 GiB`, LFM Open License v1.0) |
| Optional drafter | [`LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF) at `9222226d8d0fea777a25988e7389e543e99e4e0d`, `LFM2.5-24B-A2B-DSpark-F16.gguf` (`0.62 GiB`, [deployment-dspark.yaml](deployment-dspark.yaml)) |
| Measured | 2026-12-21 |

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-lfm2.5-24b-a2b-q8_0-32gib`) marked `outside_keystone`: deployment.yaml passes Keystone-reserved extra_args (--fit, --kv-unified) that Keystone renders from typed deployment fields; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-lfm2.5-24b-a2b-q8_0-32gib
```

## Run it

```bash
keystone engine add /path/to/llama-server --name llamacpp
keystone deploy model --file llamacpp/lfm2.5-24b-a2b-q8_0-32gib/deployment.yaml
keystone start deployment lfm25-24b-a2b-q8_0-32gib --wait
```

## Measured performance

| Metric | Plain `Q8_0` (**default**) | `Q8_0 + DSpark-9` (companion) |
|---|---:|---:|
| Peak GPU VRAM | **26.07 GiB** (`6.5 GiB` headroom) | 27.92 GiB |
| Decode, `0.5k / 2k / 8k` | **165 / 163 / 160** tok/s | 119 / 102 / 109 tok/s |
| Decode, `16k / 32k` | **151 / 139** tok/s | 91.6 / 58.1 tok/s |
| TTFT, `0.5k / 2k / 8k / 16k / 32k` | **0.085 / 0.402 / 1.43 / 2.84 / 6.20 s** | 0.183 / 0.578 / 1.69 / 3.52 / 7.45 s |
| Concurrency `C1` (512 tok, 4 rounds) | **166.6 tok/s** agg (`169.2` per stream, `53 ms` TTFT p50) | 120.5 tok/s agg (`122.1` per stream, `61 ms` TTFT p50) |
| Concurrency `C2` (512 tok, 4 rounds) | **213.1 tok/s** agg (`108.7` per stream, `101 ms` TTFT p50) | 137.7 tok/s agg (`73.2` per stream, `138 ms` TTFT p50) |
| Concurrency `C4` (512 tok, 4 rounds) | **268.2 tok/s** agg (`68.1` per stream, `148 ms` TTFT p50) | 191.3 tok/s agg (`51.8` per stream, `208 ms` TTFT p50) |

Plain `Q8_0` beats `llama.cpp` `draft-dspark` at every measured point (`has_markov_context=false` limits mixed-prompt acceptance to `19.9–22.5%`). For full `VanillaMarkov` DSpark acceleration and `C8` throughput (`582.6 tok/s` agg), use [sglang/lfm2.5-24b-a2b-fp8-dspark-32gib](../../sglang/lfm2.5-24b-a2b-fp8-dspark-32gib/). Choose this `llama.cpp Q8_0` recipe when you want the fastest single-stream decode across `8k–32k` context (`160–139 tok/s`) and `99.64%` unified prefix caching.

Full `shardiolabs-bench 0.3.1` report: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/charts/](bench/charts/) · [bench/summary/](bench/summary/) · [bench/results.json](bench/results.json) · [bench/results-dspark.json](bench/results-dspark.json).

![LFM2.5-24B-A2B Q8_0 on llama.cpp summary](bench/summary/summary-wide.png)

## Serving contract

Measured against `llama-server` (`b13560`, `LFM2.5-24B-A2B-Q8_0.gguf`, [bench/contract.json](bench/contract.json)):

- **Passed (5/6 core):** `thinking_on`, `thinking_off` (`always_on`), `tool_call` (`get_weather`), `json_schema`, `long_context_retrieval` (`28k` target tokens).
- **Prefix cache:** `99.64%` cached prompt tokens reported by usage (`1.50 s → 0.80 s` turn-2 TTFT); automated turn-2 needle text failed only because always-on `<think>` consumed the small default turn-2 token limit.

## License notice

`LiquidAI/LFM2.5-24B-A2B` and its derivative checkpoints are released under **LFM Open License v1.0** (royalty-free commercial use conditioned on the Legal Entity having under $10M annual revenue).
