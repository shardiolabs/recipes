# LFM2.5-24B-A2B: SGLang 1.0.1 vs llama.cpp b13560 & DSpark-9 Crossover (16–32 GiB)

Head-to-head comparison of **6 measured configurations** of `LiquidAI/LFM2.5-24B-A2B` (24B total / 2.45B active MoE, 30 double-gated short-convolution layers + 10 GQA layers, 131K context, always-on `<think>` reasoning) across two discrete NVIDIA GPUs on 2026-12-21:

- **32 GiB:** `1x NVIDIA RTX PRO 4500 Blackwell` (`32,623 MiB`, SM120, CUDA `13.2`) — `SGLang 1.0.1` (`FP8` plain and `FP8 + DSpark-9`) and `llama.cpp b13560` (`Q8_0` plain and `Q8_0 + DSpark-9`).
- **16 GiB:** `1x NVIDIA GeForce RTX 4090 Laptop GPU` (`16,376 MiB`, SM89) — `llama.cpp b13560` (`QAD-Q4_0` plain and `QAD-Q4_0 + DSpark-9`).

## Summary matrix

| Configuration | GPU | Peak VRAM | 0.5k / 2k / 8k / 16k / 32k (tok/s) | C1 / C2 / C4 / C8 agg (tok/s) | Per-stream @ max C | Tools-30 / GSM8K-250 |
|---|---|---:|---|---|---:|---|
| **[SGLang 1.0.1 FP8 + DSpark-9](../../sglang/lfm2.5-24b-a2b-fp8-dspark-32gib/)** | RTX PRO 4500 32 GiB | 29.57 GiB | **275** / **170** / 154 / 116 / 75.0 | 133 / 205 / **366** / **583** | **84.7** (C8) | **30/30** · **229/250 (91.6%)** |
| [SGLang 1.0.1 FP8 plain](../../sglang/lfm2.5-24b-a2b-fp8-dspark-32gib/deployment-plain.yaml) | RTX PRO 4500 32 GiB | 29.05 GiB | 115 / 116 / 111 / 109 / 104 *(48k: **108**)* | 131 / 184 / 285 / 436 | 55.4 (C8) | — |
| **[llama.cpp b13560 Q8_0 plain](../../llamacpp/lfm2.5-24b-a2b-q8_0-32gib/)** | RTX PRO 4500 32 GiB | **26.07 GiB** | 165 / 163 / **160** / **151** / **139** | **167** / **213** / 268 / — | 68.1 (C4) | — |
| llama.cpp b13560 Q8_0 + DSpark-9 | RTX PRO 4500 32 GiB | 27.92 GiB | 119 / 102 / 109 / 91.6 / 58.1 | 121 / 138 / 191 / — | 51.8 (C4) | — |
| **[llama.cpp b13560 QAD-Q4_0 plain](../../llamacpp/lfm2.5-24b-a2b-qad-q4_0-16gib/)** | RTX 4090 Laptop 16 GiB | **13.91 GiB** | 183 / **180** / **172** / **164** *(24k: **155**)* | **182** / **237** / — / — | **119.9** (C2) | **30/30** · 221/250 (88.4%) *(via DSpark run, same weights)* |
| llama.cpp b13560 QAD-Q4_0 + DSpark-9 | RTX 4090 Laptop 16 GiB | 15.57 GiB | **202** / 140 / 143 / 120 *(24k: 77.4)* | 137 / 163 / — / — | 87.4 (C2) | **30/30** · 221/250 (88.4%) |

## Key engineering findings

1. **Why DSpark-9 wins big on SGLang 1.0.1 but loses on `llama.cpp b13560`:**
   - `SGLang 1.0.1` loads `Lfm2DSparkDraftModel` with its full **`VanillaMarkov`** head (`gamma=9`), delivering **2.39×** speedup at `0.5k` (`275` vs `115 tok/s`), **+39–47%** across `2k–8k`, and **+33.7%** higher `C8` aggregate throughput (`582.6` vs `435.7 tok/s`, holding `84.7 tok/s` per stream at `204 ms` TTFT).
   - `llama.cpp b13560` currently runs `draft-dspark` with `has_markov_context=false`, yielding only **19.9–23.3%** draft acceptance on mixed prompts (though **56.1%** on math/code). Combined with the target's ultra-cheap 2.45B active footprint, plain `llama.cpp` decoding outperforms `draft-dspark` across `1k–32k` and `C1–C4` on both 16 GiB (`QAD-Q4_0`) and 32 GiB (`Q8_0`) while saving `1.65–1.85 GiB` VRAM.
2. **Long-context DSpark crossover on SGLang (`16k`):**
   - `LFM2.5-24B-A2B` has **30 O(1) short-convolution layers** and only 10 GQA layers, so plain `SGLang FP8` stays nearly flat from `0.5k` (`115 tok/s`) to `48k` (`108 tok/s`).
   - The DSpark drafter has **5 full-attention layers**, whose KV bandwidth grows linearly with context length: DSpark-9 crosses plain FP8 at **16k** (`116` vs `109 tok/s`), then trails at **32k** (`75.0` vs `104 tok/s`) and **48k** (`56.3` vs `108 tok/s`).
3. **Prefill vs prefix-cache tradeoff:**
   - `SGLang 1.0.1` prefills **3–4× faster** than `llama.cpp` on the same RTX PRO 4500 (`0.32 s` vs `1.43 s` at `8k`; `1.45 s` vs `6.20 s` at `32k`), but does not yet reuse hybrid short-conv prefix caches across turns.
   - `llama.cpp` with `--kv-unified` hits **99.64%** cached prompt tokens (`22.1×` TTFT speedup on 16 GiB: `1.06 s → 0.048 s` at `8k`).

Full report and charts: [summary.md](summary.md) · [report.html](report.html) · [data.csv](data.csv) · [charts/](charts/) · [summary/](summary/).

![LFM2.5-24B-A2B summary across engines and DSpark-9](summary/summary-wide.png)

![Context sweep decode speed across all 6 configurations](charts/context-decode_tps.png)

![Aggregate throughput across concurrency levels](charts/concurrency-aggregate_tps.png)
