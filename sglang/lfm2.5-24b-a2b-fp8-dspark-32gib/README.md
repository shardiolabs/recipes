# LFM2.5-24B-A2B FP8 + DSpark-9 on SGLang, 32 GiB (C8)

Measured on one discrete NVIDIA RTX PRO 4500 Blackwell (32 GiB VRAM) with `SGLang 1.0.1` (`CUDA 13.2`). Pairing `LiquidAI/LFM2.5-24B-A2B-FP8` (`23.07 GiB`) with the official `LFM2.5-24B-A2B-DSpark` drafter (`0.61 GiB`, `VanillaMarkov` head, block size `9`) reaches **275 tok/s** at `0.5k` (**2.39×** plain FP8), **170–154 tok/s** across `2k–8k`, and **582.6 tok/s aggregate at `C8`** (**84.7 tok/s** per stream, **204 ms** TTFT p50) with **30/30 Tools (100%)** and **229/250 GSM8K (91.6%)**.

| | |
|---|---|
| Test hardware | 1x NVIDIA RTX PRO 4500 Blackwell, compute capability 12.0, 32 GiB VRAM (`32,623 MiB`), x86_64 |
| System | Ubuntu 24.04, NVIDIA driver `595.112.07`, CUDA `13.2`, PyTorch `2.15.0+cu132`, Triton `3.9` |
| Engine | `SGLang 1.0.1` (`--tool-call-parser lfm2`, `--reasoning-parser qwen3-thinking`) |
| Model | [`LiquidAI/LFM2.5-24B-A2B-FP8`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8) at `f54bf39547fd5b7955abb9fe8d1b151e31fbbddb` (`23.07 GiB`, 128×128 blockwise FP8, LFM Open License v1.0) |
| Drafter | [`LiquidAI/LFM2.5-24B-A2B-DSpark`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark) at `e052e5b1dd103c38cdd4f8ddc068d7dea4586f55` (`0.61 GiB`, 5 full-attention layers + `VanillaMarkov` head, block size `9`) |
| Measured | 2026-12-21 |

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/sglang-lfm2.5-24b-a2b-fp8-dspark-32gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-sglang --path sglang
keystone bundle show shardio-sglang/shardio/sglang-lfm2.5-24b-a2b-fp8-dspark-32gib
```

## Run it

1. Download the pinned DSpark drafter snapshot:

```bash
hf download LiquidAI/LFM2.5-24B-A2B-DSpark \
  --revision e052e5b1dd103c38cdd4f8ddc068d7dea4586f55 \
  --local-dir /home/me/drafters/LFM2.5-24B-A2B-DSpark
```

2. Install `SGLang 1.0.1` (with `ninja` in the venv for `sm_120f` / FlashInfer JIT) and register it:

```bash
keystone engine add /path/to/venv-sglang --name sglang \
  --approve-option=--speculative-draft-model-path --approve-path /home/me/drafters
keystone deploy model --file sglang/lfm2.5-24b-a2b-fp8-dspark-32gib/deployment.yaml
keystone start deployment lfm25-24b-a2b-fp8-dspark-32gib --wait
```

Operational notes from the measurement:
- **Containerized / overlayfs disk loading:** `--model-loader-extra-config '{"enable_multithread_load": false}'` reduced shard loading on overlayfs from ~402 s/shard (multi-threaded mmap contention) to **4.2 s/shard** (**42.2 s** total for all 10 FP8 shards + `0.43 s` for DSpark).
- **First-start JIT:** On an empty cache, `sm_120f` `fp8_blockwise_scaled_mm` compilation takes ~4.5 min; subsequent starts reuse the cache.
- **KV pool:** Only 10 of 40 layers use GQA (30 are O(1) short convolutions), so `--mem-fraction-static 0.85` fits **60,976 BF16 KV tokens** in `1.16 GB` target KV + `0.58 GB` draft KV + `0.23 GB` conv state (**29.57 GiB** peak VRAM).

## Measured performance (DSpark-9 vs plain FP8)

| Metric | `FP8 + DSpark-9` (**default**) | `FP8` plain ([deployment-plain.yaml](deployment-plain.yaml)) |
|---|---:|---:|
| Peak GPU VRAM | 29.57 GiB | 29.05 GiB |
| Decode, `0.5k / 1k / 2k / 4k / 8k` | **275 / 187 / 170 / 160 / 154** tok/s | 115 / 113 / 116 / 114 / 111 tok/s |
| Decode, `16k / 32k / 48k` | **116** / 75.0 / 56.3 tok/s | 109 / **104** / **108** tok/s |
| TTFT, `2k / 8k / 16k / 32k / 48k` | **0.113 / 0.322** / 0.661 / 1.65 / 2.70 s | 0.154 / 0.332 / **0.638 / 1.45 / 2.38 s** |
| Concurrency `C1` (512 tok, 4 rounds) | **133.1** agg (**138.3** per stream, `175 ms` TTFT p50) | 130.8 agg (134.0 per stream, `99 ms` TTFT p50) |
| Concurrency `C2` (512 tok, 4 rounds) | **204.7** agg (**116.4** per stream, `179 ms` TTFT p50) | 184.0 agg (95.0 per stream, `162 ms` TTFT p50) |
| Concurrency `C4` (512 tok, 4 rounds) | **366.0** agg (**99.8** per stream, `211 ms` TTFT p50) | 285.3 agg (73.9 per stream, `217 ms` TTFT p50) |
| Concurrency `C8` (512 tok, 4 rounds) | **582.6** agg (**84.7** per stream, `204 ms` TTFT p50) | 435.7 agg (55.4 per stream, `201 ms` TTFT p50) |

**DSpark context crossover:** DSpark-9 delivers **+39% to +139%** faster decode across `0.5k–8k` and **+33.7%** higher `C8` aggregate throughput (`+52.9%` per-stream speed at `C8`). Past **16k** single-stream context, the drafter's 5 full-attention layers become bandwidth-bound relative to the target's 30 O(1) convolution layers, so **plain FP8** wins by **+39% at 32k** and **+92% at 48k** (`104–108 tok/s` flat). Use [deployment-plain.yaml](deployment-plain.yaml) for long-context workloads.

Full `shardiolabs-bench 0.3.1` report: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/charts/](bench/charts/) · [bench/summary/](bench/summary/) · [bench/results.json](bench/results.json) · [bench/results-plain.json](bench/results-plain.json).

![LFM2.5-24B-A2B FP8 on SGLang summary](bench/summary/summary-wide.png)

## Accuracy and serving contract

Measured at `C=8`, `temperature: 0`, `max_tokens: 4096` (`eval_accuracy.py`):

- **Tools-30:** **30 / 30 (100.0%)** — `30` valid JSON, `30` right function, `30` required args present, `0` markup leaks, `0` errors ([bench/accuracy/tools.json](bench/accuracy/tools.json))
- **GSM8K-250:** **229 / 250 (91.6%)** — `15` length-truncated at 4096 tokens, `0` errors (`229/235 = 97.4%` on non-truncated responses) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json))
- **Serving contract ([bench/contract.json](bench/contract.json), `--thinking-off-mode always_on`):**
  - **Passed (5/6 core + prestream error survival):** `thinking_on`, `thinking_off` (`always_on`), `tool_call` (`get_weather` via native `--tool-call-parser lfm2`), `json_schema`, `long_context_retrieval` (`32k` target tokens), `prestream_error_survival`.
  - **Prefix cache note:** SGLang 1.0.1 did not report `cached_tokens` on the hybrid short-conv + GQA `lfm2_moe` architecture (8k multi-turn `prefix-reuse` TTFT stayed ~`0.31 s` across turns 1–3). When multi-turn prefix reuse dominates, `llama.cpp` achieves `99.64%` cache hits.

## License notice

`LiquidAI/LFM2.5-24B-A2B` and its derivative checkpoints are released under **LFM Open License v1.0** (royalty-free commercial use conditioned on the Legal Entity having under $10M annual revenue).
