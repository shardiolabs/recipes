# Muse-Glimmer-1.5-30B vs. Sub-40B Open-Weights Peers on RTX 5090 (32 GiB)

Head-to-head throughput, latency, and memory comparison of **six open-weights models sized for a single 32 GiB Blackwell GPU** — measured apples-to-apples on **1× NVIDIA GeForce RTX 5090 (32 GB, SM120)** through [Keystone](https://github.com/shardiolabs/keystone) `0.5.0` and `shardiolabs-bench 0.3.1` (`2026-12-19`, `temperature: 0`, 3 runs/context point at `max_tokens=128`, 3 rounds/concurrency level `C1/C2/C4/C8` at `max_tokens=512`).

The lineup covers the **exact four coding & agentic peers** led by **Muse-Glimmer-1.5-30B** on the **Artificial Analysis Intelligence Index v5.1** (`Muse-Glimmer-1.5` `31`, `Qwen4-35B-A3B` `25`, `Qwen3.8-27B` `20`, `Inkling-2-Mini` `19`), plus **`Nemotron-3.5-Lightning-30B-A3B`** (`24`, hybrid Mamba-2 MoE speed ceiling) and **`Gemma-4-31B`** (31B dense NVFP4 without a speculative drafter).

## Master Results (All 6 Models on 1× RTX 5090 32 GB, vLLM)

| Model | Params / Arch | Quant / Speculation | Engine | AA Index (v5.1) | Peak VRAM | Decode `0.5k / 8k / 30k` (tok/s) | 30k TTFT | Concurrency `C1 / C2 / C4 / C8` (tok/s) |
|---|---|---|---|---:|---:|---|---:|---|
| **[Muse-Glimmer-1.5-30B](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib/)** | 30B dense (hybrid SWA) | Upstream Meta NVFP4 + DFlash-2 (`nvfp4_swa_fp8` KV) | `vLLM` PR `#75696` | **31** *(#1 <40B)* | `28.30 GiB` | `222 / 174 / 151` *(60k: `157`)* | `3.48 s` | `200 / 371 / 537 / 790` |
| **[Qwen4-35B-A3B](../../vllm/qwen4-35b-a3b-nvfp4-32gib/)** | 35B MoE (3B active, host PLE) | **`shardiolabs`** NVFP4 (`fp8` KV) | `vLLM 0.35.0` | **25** | `28.41 GiB` | `173 / 171 / 170` | `2.05 s` | `167 / 275 / 509 / 847` |
| **[Nemotron-3.5-Lightning-30B](../../vllm/nemotron-3.5-lightning-30b-a3b-nvfp4-32gib-gb10/)** | 30B MoE (3B active, Mamba-2) | NVIDIA NVFP4 (`fp8` KV) | `vLLM 0.35.0` | **24** | **`24.04 GiB`** | **`408 / 408 / 399`** | **`1.51 s`** | **`383 / 554 / 881 / 1,296`** |
| **[Qwen3.8-27B](../../vllm/qwen3.8-27b-shardiolabs-nvfp4-gb10/)** | 27B dense (GDN + attn) | **`shardiolabs`** NVFP4 + DFlash-2 (`fp8` KV) | `vLLM 0.35.0` | **20** | `28.47 GiB` | `391 / 223 / 229` | `2.77 s` | `214 / 398 / 706 / 778` |
| **[Inkling-2-Mini](../../vllm/inkling-2-mini-32gib/)** | Hybrid looped | Upstream + DSpark-7 (`BF16` KV) | `vLLM 0.35.0` | **19** | `27.91 GiB` | `250 / 273 / 229` | `5.34 s` | `278 / 394 / 512 / 530` |
| **[Gemma-4-31B](../../vllm/gemma-4-31b-nvfp4-32gib/)** | 31B dense (hybrid SWA) | RedHatAI NVFP4 (`fp8` KV, no drafter) | `vLLM 0.35.0` | *— (v4.x: 39)* | `26.27 GiB` | `70.1 / 68.3 / 65.9` *(60k: `62.8`)* | `4.02 s` | `69.8 / 138 / 272 / 512` |

*(Artificial Analysis Intelligence Index v5.1 scores reflect `xhigh` reasoning where published; the 4B–40B open-weights median is `17`. Gemma-4-31B has a published v4.x score of `39` and no v5.1 score yet.)*

## 1. Sub-40B Coding & Agentic Peers (4-Model Direct Comparison)

Full summary table: [bench/coding-4-peers/summary.md](bench/coding-4-peers/summary.md) · Interactive card: [bench/coding-4-peers/summary/summary.html](bench/coding-4-peers/summary/summary.html).

![Shardio Labs summary: Muse-Glimmer-1.5 vs. sub-40B coding peers](bench/coding-4-peers/summary/summary-wide.png)

- **Muse-Glimmer-1.5-30B (AA `31`) holds its own on speed against smaller-active-param and custom-quantized rivals:**
  - **vs. Qwen4-35B-A3B (`shardiolabs` NVFP4, AA `25`):** Muse-Glimmer-1.5 leads at `C1` (`200 vs 167`, `+20%`), `C2` (`371 vs 275`, `+35%`), and `C4` (`537 vs 509`, `+6%`) while sitting `+6` points higher on AA v5.1. Qwen4-35B-A3B pulls ahead on 30k prefill (`2.05 s vs 3.48 s`, `−41%`) and `C8` aggregate (`847 vs 790`, `+7%`), with dead-flat `173→170 tok/s` decode across `0.5k–30k`.
  - **vs. Qwen3.8-27B (`shardiolabs` NVFP4 + DFlash-2, AA `20`):** Both dense + DFlash-2 models finish essentially tied at `C8` (`790 vs 778 tok/s`), while `shardiolabs/Qwen3.8-27B-NVFP4` leads at `C4` (`706 vs 537`, `+31%`) and `30k` decode (`229 vs 151`, `+51%`). Crucially, the Shardio Labs Qwen3.8 checkpoint quantizes **all 257 linear layers** (including attention and GDN) to native SM120 FP4 (`FlashInferCutlassNvFp4LinearKernel`), whereas Meta's upstream `Muse-Glimmer-1.5-30B-NVFP4` leaves **157 attention/head projections on W4A16 Marlin** — indicating meaningful headroom for a future full-NVFP4 Muse-Glimmer quant.
  - **vs. Inkling-2-Mini (DSpark-7, AA `19`):** Inkling-2-Mini's looped DSpark-7 head leads single-stream real prompts (`278 vs 200 tok/s`), but Muse-Glimmer-1.5 pulls ahead by `C4` (`537 vs 512`), wins `C8` by **`+49%`** (`790 vs 530`), and cuts 30k TTFT by **`35%`** (`3.48 s vs 5.34 s`) with `+12` higher AA v5.1 intelligence.

## 2. Full 6-Model 32 GiB RTX 5090 Field

Full summary table: [bench/all-6-peers/summary.md](bench/all-6-peers/summary.md) · Interactive card: [bench/all-6-peers/summary/summary.html](bench/all-6-peers/summary/summary.html).

![Shardio Labs summary: 32 GiB RTX 5090 6 open-weights models](bench/all-6-peers/summary/summary-wide.png)

- **DFlash-2 value on 30B dense models (`Muse-Glimmer-1.5-30B` vs. `Gemma-4-31B`):** Both are ~30B dense hybrid-SWA NVFP4 checkpoints on SM120 (`28.3` vs `26.3 GiB` peak). Adding DFlash-2 lifts Muse-Glimmer-1.5 to **`2.9×` faster single-stream decode** (`200 vs 69.8 tok/s`), **`2.3×` faster 30k decode** (`151 vs 65.9`), **`2.5×` faster 60k decode** (`157 vs 62.8`), and **`1.54×` higher `C8` aggregate** (`790 vs 512`).
- **Pure speed ceiling (`Nemotron-3.5-Lightning-30B-A3B`, AA `24`):** With 23 Mamba-2 + 6 attention layers and only 3B active parameters, Nemotron-3.5-Lightning sets the 32 GiB speed ceiling at **`408→399 tok/s`** single-stream (`2.6×` Muse-Glimmer at 30k), **`1.51 s`** 30k TTFT (`−57%`), and **`1,296 tok/s` at `C8`** (`+64%`) in just `24.04 GiB` peak VRAM — trading 7 AA v5.1 points for maximum throughput.

## Artifacts & Reproduction

- Raw RTX 5090 `results.json` files and deployment YAMLs for the 5 peer runs live under [raw/](raw/); Muse-Glimmer-1.5-30B raw data lives in [vllm/muse-glimmer-1.5-30b-nvfp4-32gib/bench/results.json](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib/bench/results.json).
- Multi-series `shardiolabs-bench 0.3.1` reports:
  - [bench/coding-4-peers/summary.md](bench/coding-4-peers/summary.md) ([report.html](bench/coding-4-peers/report.html) · [summary card](bench/coding-4-peers/summary/summary.html))
  - [bench/all-6-peers/summary.md](bench/all-6-peers/summary.md) ([report.html](bench/all-6-peers/report.html) · [summary card](bench/all-6-peers/summary/summary.html))
