# Qwen4-35B-A3B: Betelgeuse v0.10.1 (DFlash2 + GSQ-RCO) vs. stock llama.cpp (8–16 GiB)

[Raw evidence & OOM logs](bench/) · [All Qwen4 recipes](../qwen4-35b-a3b/) · [16 GiB GSQ-RCO recipe](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/) · [8 GiB 1×32k recipe](../../llamacpp/qwen4-35b-a3b-iq1s-8gib/) · [8 GiB 8×16k recipe](../../llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k/)

Same-machine comparison on an **NVIDIA GeForce RTX 4090 Laptop 16 GB** (`x86_64`, SM89, CUDA 13.5, `61 GiB` RAM) evaluating the components behind Betelgeuse's published Qwen4-35B-A3B benchmarks ([`Betelgeuse-AI/Betelgeuse`](https://github.com/Betelgeuse-AI/Betelgeuse) `v0.10.1`, [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at `38e9fe26`, and [`Betelgeuse-AI/sagittarius-a`](https://huggingface.co/Betelgeuse-AI/sagittarius-a) `MXFP4` DFlash2 at `94f939c5`) against clean unpatched stock **`llama.cpp 1.2.0-dev`** (`5c9cd37`, `b13639`) and **Keystone `0.5.7`**.

## TL;DR

1. **Where Betelgeuse wins:** On the same `UD-IQ1_S` weights, `bel-server v0.10.1`'s `--spec-draft-adaptive --spec-verify batched` outperforms stock `llama.cpp`'s fixed-width `n=7` DFlash2 (**`129.01` vs. `115.47 tok/s`**, $\tau = 2.46$ vs. $2.15$, acceptance `50.1%` vs. `16.6%`) because adaptive width avoids verifying 8 tokens when confidence drops.
2. **Where stock `llama.cpp` + embedded `MTP n=2` leads:** On the same GPU and VRAM cap, stock `llama.cpp 1.2.0-dev` with Qwen4's embedded `draft-mtp` (`n=2`, zero external drafter) achieves a higher overall median than `bel-server v0.10.1` + `Sagittarius-A` across **all three matched configurations** (ahead in all four prompt categories on `UD-IQ1_S`; `bel-server` edges ahead by `<1%` on math for 12 GiB `GSQ IQ3_XXS` and on code for 16 GiB `GSQ IQ3_XXS`):
   - **12 GiB cap (`11.28 GiB` free), `UD-IQ1_S`:** **`148.84 tok/s`** (`10.0 GiB`) vs. `bel-server` `129.01 tok/s` (`10.2 GiB`) (**+15.4%**), and stock scales to `350 tok/s` at `C8` while `bel-server` + `Sagittarius-A` OOMs at `-np 8` ([log](bench/oom-logs/bel-12g-ud-iq1s-np8-oom.log)).
   - **12 GiB cap (`11.28 GiB` free), `GSQ-RCO IQ3_XXS`:** Betelgeuse's documented `--moe-cache-mib 4096` config OOMed by `511.5 MiB` under the `11.28 GiB` cap ([log](bench/oom-logs/bel-12g-gsq-iq3xxs-cache4096-oom.log)); at `--moe-cache-mib 3072` (`-c 4096`), `bel-server` scored `74.37 tok/s` (`10.7 GiB`) vs. stock `llama.cpp` `--cpu-moe --moe-cache-mib 6144 + MTP n=2` (`-c 16384`) at **`79.53 tok/s`** (`8.8 GiB`, **+6.9% faster, 4× longer context, 1.9 GiB less VRAM**).
   - **16 GiB full GPU, `GSQ-RCO IQ3_XXS`:** Stock `llama.cpp + MTP n=2` hit **`138.30 tok/s`** (`14.65 GiB`) vs. `bel-server` + `Sagittarius-A` at `127.04 tok/s` (`14.63 GiB`, **+8.9%**).
3. **What we adopted into stock `llamacpp/` recipes (zero fork required):**
   - **8 GiB `--moe-cache-mib` upgrade (Keystone `0.5.7`):** Switching our 8 GiB `UD-IQ1_S` recipes from static `--n-cpu-moe` to stock `llama.cpp`'s `--cpu-moe --moe-cache-mib --moe-cache-cpu-share 0` raised **1×32k sweep decode from `40.5–42.9` → `102.3–105.2 tok/s` (~2.5×)** and **8×16k C8 from `47.5` → `159.2 tok/s` (3.35×)** at `6.90–6.99 GiB` peak VRAM — matching the 8 GiB single-stream range (`95–109 tok/s`) previously measured only on [Atomic Engine r5](../qwen4-35b-a3b-atomic-vs-llamacpp/) while keeping 8-slot concurrency and `6/6` + `--replay-probes` compliance.
   - **16 GiB `GSQ-RCO Q3_K_XXS` recipe (Keystone `0.5.7`):** [llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/) (`ngram-Q8_0.gguf` via native `ple_file` + `--lazy-mode on`) scores **243/250 (97.2%) GSM8K** (+4 over `UD-IQ2_S`'s `239/250`) and **29/30 Tools**, prefills at **4,831 tok/s @ 16k** (`4×16k`), and reaches **`131.1 tok/s` 8-prompt diverse C1** (`141.1 tok/s` on Keystone's 3-prompt code C1, `1×32k + MTP n=2`, `13.67 GiB`) or **`247.9 tok/s` C4** (`4×16k`, `13.74 GiB`).
4. **Why we did not promote `bel-server`:** Stock `llama.cpp` + `MTP n=2` leads on both tested tiers (`12 GiB` and `16 GiB`; `bel-server` was not tested at `8 GiB`), supports `C8` concurrency cleanly, and avoids Betelgeuse `v0.10.1`'s documented limitations (SM86-only prebuilt target, non-bitwise batched verifier, open recurrent-replay divergence defect listed in its release notes, and >32K GSQ degeneration on BasinKV LONG).

---

## Claim decomposition: published peak vs. deployment-grade baseline

Before comparing numbers across hardware, decompose what Betelgeuse's own `docs/benchmarks.md` and `research/qwen4/q3.21-gsq-optimisation.md` actually measure:

| Dimension | Betelgeuse `v0.10.1` published reference | Shardio Labs recipes (`shardiolabs-bench` / Keystone `0.5.7`) |
|---|---|---|
| **Hardware** | RTX 3060 12 GB (SM86, x86_64), i5-12400, 16 GB DDR4 | RTX 4090 Laptop 16 GB (`7.28` / `11.28 GiB` hard `cudaMalloc` caps for 8 / 12 GiB fit; note 4090 Laptop memory bandwidth exceeds RTX 3060) |
| **Headline labels** | "Adaptive" (`149.08`) and "Batched" (`195.33`) use the **same engine flags** (`--spec-draft-adaptive` + `BEL_EXPERIMENTAL_DFLASH2_BATCH=1`); the difference is **prose vs. coding** (`CODE * 2` quicksort snippet), best-of-3 peak (`195.33 / 181.51 / 190.03`) over `128` output tokens | Stratified 8-prompt diverse screens (`2 code / 2 math / 2 prose / 2 agentic`) plus Keystone `0.5.7` context sweeps and concurrency runs (`512` output tokens, sustained **median with min–max range**) |
| **PLE table** | Borrowed `UD-IQ4_XS` PLE shard (`q3.20` notes: "throughput findings only, no quality claims") | Official `ISTA-DASLab` `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` via `ple_file` + `--lazy-mode on` |
| **Context & slots** | `-c 4096 -np 1` (`512K` BasinKV LONG degenerates above 32K populated on GSQ per `docs/models.md`) | `1×32k` C1 and `4×16k` / `8×16k` C4–C8 (`0.5k–30k` context sweeps) |
| **Contract & quality** | No C8 or GSM8K/Tools data published | `6/6` chat-contract + `--replay-probes` (branched truncate-and-restore replay + sustained coherence) + pinned `GSM8K-250` & `Tools-30` |

---

## 1. 12 GiB cap (`11,549 MiB` / `11.28 GiB` free VRAM): DFlash2 vs. MTP vs. `bel-server`

All rows ran on the same RTX 4090 Laptop under the same `11,549 MiB` (`11.28 GiB`) free-VRAM pin, evaluating 8 diverse prompts (2 `code`, 2 `math`, 2 `prose`, 2 `agentic` from `prompts-workloads.json`), `max_tokens: 512`, `temperature: 0`, `seed: 42`. Raw JSONs: [bench/12gib-ud-iq1s/](bench/12gib-ud-iq1s/) and [bench/gsq-iq3xxs/](bench/gsq-iq3xxs/).

| Engine & Spec | Quant | Diverse C1 Median (tok/s) | Min–Max | Code | Math | Prose | Agentic | Accept % | $\tau$ (tok/step) | Peak VRAM |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `llama.cpp b13639` + `MTP n=2`** | `UD-IQ1_S` | **148.84** | 129.7–195.4 | 142.6 | **174.9** | **142.1** | **148.8** | **60.6%** | 2.20 | **10.0 GiB** (`10,186 MiB`) |
| Stock `llama.cpp b13639` + `MTP n=3` | `UD-IQ1_S` | 139.32 | 110.7–183.3 | **148.4** | 171.5 | 114.0 | 129.6 | 50.2% | **2.49** | 10.0 GiB (`10,186 MiB`) |
| `bel-server v0.10.1` + `Sagittarius-A` (adaptive+batched) | `UD-IQ1_S` | 129.01 | 117.7–193.2 | 129.8 | 172.2 | 123.4 | 125.1 | 50.1% | 2.46 | 10.2 GiB (`10,420 MiB`) |
| Stock `llama.cpp b13639` (no-spec) | `UD-IQ1_S` | 120.25 | 118.5–120.8 | 120.3 | 120.0 | 119.7 | 120.2 | — | — | 9.3 GiB (`9,544 MiB`) |
| Stock `llama.cpp b13639` + `Sagittarius-A` `n=3` | `UD-IQ1_S` | 118.31 | 100.9–149.2 | 124.3 | 145.0 | 108.5 | 107.5 | 33.5% | 2.00 | 9.9 GiB (`10,182 MiB`) |
| Stock `llama.cpp b13639` + `Sagittarius-A` `n=7` | `UD-IQ1_S` | 115.47 | 95.7–175.2 | 121.8 | 149.7 | 103.1 | 102.7 | 16.6% | 2.15 | 10.0 GiB (`10,190 MiB`) |
| Stock `llama.cpp b13639` + Unsloth DFlash2 `Q4_K_M` `n=7` | `UD-IQ1_S` | 113.13 | 91.4–171.3 | 123.9 | 145.8 | 101.9 | 98.7 | 17.1% | 2.19 | 10.0 GiB (`10,208 MiB`) |
| Stock `llama.cpp b13639` + Unsloth DFlash2 `Q8_0` `n=7` | `UD-IQ1_S` | 112.78 | 93.2–165.6 | 121.7 | 143.1 | 103.2 | 99.1 | 17.7% | 2.22 | 10.1 GiB (`10,390 MiB`) |
| Stock `llama.cpp b13639` + `Sagittarius-A` `p-min=0.3 / 0.5` | `UD-IQ1_S` | 93.33 / 94.89 | 70.8–167.7 | 95.9 / 102.8 | 130.9 / 109.1 | 75.5 / 77.6 | 86.4 / 87.8 | 26.6% / 56.0% | 2.05 / 1.80 | 10.0 GiB |
| `bel-server v0.10.1` (no-spec) | `UD-IQ1_S` | 111.27 | 109.7–117.1 | 111.8 | 117.1 | 109.7 | 110.7 | — | — | 9.3 GiB (`9,556 MiB`) |
| **Stock `llama.cpp b13639` `--moe-cache-mib 6144` + `MTP n=2`** (`-c 16384`) | `GSQ IQ3_XXS` | **79.53** | 74.1–94.5 | 83.0 | 88.5 | 75.0 | 76.5 | 60.8% | 2.21 | **8.8 GiB** (`8,982 MiB`) |
| `bel-server v0.10.1` `--moe-cache-mib 3072` + `Sagittarius-A` (`-c 4096`) | `GSQ IQ3_XXS` | 74.37 | 65.3–105.9 | 80.0 | **89.0** | 67.7 | 71.5 | 57.1% | 2.33 | 10.7 GiB (`10,912 MiB`) |
| `bel-server v0.10.1` `--moe-cache-mib 4096` + `Sagittarius-A` (`-c 4096`) | `GSQ IQ3_XXS` | **OOM** | — | — | — | — | — | — | — | Failed alloc `511.5 MiB` ([log](bench/oom-logs/bel-12g-gsq-iq3xxs-cache4096-oom.log)) |
| `bel-server v0.10.1` `-np 8` (`8×16k`) + `Sagittarius-A` | `UD-IQ1_S` | **OOM** | — | — | — | — | — | — | — | Failed alloc `200.6 MiB` ([log](bench/oom-logs/bel-12g-ud-iq1s-np8-oom.log)) |

**Why stock `MTP n=2` beats DFlash2 on GGUF MoE:** On a 256-expert MoE, verifying a fixed 8-token DFlash2 block (`n=7`) fans out far more distinct expert reads per target forward pass than verifying 3 tokens (`MTP n=2`), while DFlash2's 5-layer block-diffusion head + 5 hidden-state extractions achieve essentially the same $\tau$ (`2.15–2.22`) as Qwen4's embedded 1-layer MTP (`2.20`) on thinking-enabled diverse prompts. Truncating with `--spec-draft-p-min` hurts stock `llama.cpp` further (`93–95 tok/s`) by breaking uniform batch shapes.

**Contract note on `bel-server v0.10.1`:** On resident `UD-IQ1_S` (`-c 32768`, no MoE offload, no BasinKV), `bel-server v0.10.1` passed `6/6` core contract checks, `branched_prefix_replay` (`exact_match: true`), and `long_context_coherence` at `16k` (`4-gram: 1.0`, [JSON](bench/12gib-ud-iq1s/4b3-bel-contract.json)). Its recurrent-replay defect remains open in `v0.10.1` release notes for truncate-and-restore agent sessions, and it remains single-slot under the 12 GiB cap.

---

## 2. 16 GiB full GPU: `GSQ-RCO Q3_K_XXS` vs. `GSQ-RCO IQ3_XXS` vs. `bel-server`

Matched 8-prompt diverse screens (`512` tok, [bench/16gib-gsq-q3kxxs/](bench/16gib-gsq-q3kxxs/) and [bench/gsq-iq3xxs/](bench/gsq-iq3xxs/)) plus Keystone `0.5.7` full `shardiolabs-bench` sweeps (`ngram-Q8_0.gguf`, `--lazy-mode on`). Note that Keystone `shardiolabs-bench` `C1` runs 3 rounds of `code` prompts (`prompts-workloads.json`), so matched 8-prompt diverse screens are used as the primary comparison column below:

| Configuration | 8-Prompt Diverse C1 (tok/s) | Code / Math / Prose / Agentic | Keystone `shardiolabs-bench` (`code` C1 / Concurrency) | Prefill @ 16k | Peak VRAM | Quality & Contract |
|---|---:|---|---|---:|---:|---|
| **Stock `GSQ IQ3_XXS` `1×32k` + `MTP n=2`** (screen) | **138.30** ($\tau=2.20$) | 137.4 / **162.8** / **128.6** / **138.3** | — | — | 14.65 GiB | Near 14.7 GiB KS limit |
| **Stock `GSQ Q3_K_XXS` `1×32k` + `MTP n=2`** | **131.1** ($\tau=2.24$) | **141.2** / 157.3 / 114.2 / 112.7 | **141.1** code C1 (`147.1`/stream, $\tau=2.30$) | 4,394 tok/s | **13.67 GiB** | **6/6 + replay + 28k coherence** |
| `bel-server v0.10.1` `GSQ IQ3_XXS` + `Sagittarius-A` (full GPU) | 127.04 ($\tau=2.36$) | 137.6 / 157.0 / 109.6 / 122.8 | — | — | 14.63 GiB | **-8.1% vs. stock `IQ3_XXS + MTP2`** |
| **Stock `GSQ Q3_K_XXS` `4×16k`** (Keystone `0.5.7`) | 99.4 (`1×32k` no-spec screen) | 100.3 / 99.6 / 98.4 / 99.3 | **103.2** code C1 / **165.1** C2 / **247.9** C4 | **4,831 tok/s** | **13.74 GiB** | **GSM8K `243/250`, Tools `29/30`, 6/6 + replay** |
| Stock `GSQ IQ3_XXS` `1×32k` (no-spec) | 108.1 | 108.1 / 108.7 / 107.7 / 108.4 | 102.5 code C1 (`105.4`/stream) | 4,380 tok/s | 14.06 GiB | 6/6 + replay + 28k coherence |
| Stock `GSQ Q3_K_XXS` + `Sagittarius-A` `n=7` (screen) | 97.19 ($\tau=2.15$) | 92.7 / 130.2 / 97.6 / 94.2 | — | — | 13.65 GiB | Slower than no-spec (`99.4`) |

- On matched `1×32k` layouts (`Q3_K_XXS + MTP` vs. `IQ3_XXS`), scalar `Q3_K_XXS` (`12.07 GiB` GPU) prefills **+11% faster at 2k** (`3,385` vs. `3,046 tok/s`), **+3% faster at 8k** (`4,260` vs. `4,128 tok/s`), and **+0.3% at 16k** (`4,394` vs. `4,380 tok/s`); on the `4×16k` layout, `Q3_K_XXS` reaches **`4,831 tok/s` at 16k** (`3,794` at 2k, `4,838` at 8k). `Q3_K_XXS` also saves `1.0 GiB` VRAM vs. `IQ3_XXS`, letting both `4×16k` and `1×32k + MTP n=2` sit ~1 GiB inside Keystone's `14.7 GiB` managed 16 GB limit.
- Promoted as [llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib](../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/).

---

## 3. 8 GiB cap (`7,455 MiB` / `7.28 GiB` free VRAM): Stock `--moe-cache-mib` closes the 8 GiB gap

Measured end-to-end through **Keystone `0.5.7`** on `UD-IQ1_S` (`Q8_0` KV). Note that in `shardiolabs-bench`, `C1` runs 3 code prompts while `C2 / C4 / C8` mix code, math, and prose prompts from `prompts-workloads.json`:

| 8 GiB Config | MoE placement | `0.5k–30k` Decode (tok/s) | Code C1 / C2 / C4 / C8 (tok/s) | Peak VRAM | Speedup vs. shipped |
|---|---|---|---:|---:|---:|
| Shipped `1×32k` (Keystone `0.2.3`) | `--n-cpu-moe 16` | 40.5–42.9 | 37.0 | 6.81 GiB | 1.00× |
| **Upgraded [1×32k](../../llamacpp/qwen4-35b-a3b-iq1s-8gib/) (Keystone `0.5.7`)** | `--cpu-moe --moe-cache-mib 4608` | **102.3–105.2** | **97.8** (`103.0`/stream) | **6.99 GiB** | **~2.5×** |
| Shipped `8×16k` (Keystone `0.2.3`) | `--n-cpu-moe 26` | 27.5–31.2 (`0.5k–16k`) | 29.2 / 35.6 / 32.1 / 47.5 | 7.02 GiB | 1.00× |
| **Upgraded [8×16k](../../llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k/) (Keystone `0.5.7`)** | `--cpu-moe --moe-cache-mib 2560` | **95.1–99.0** (`0.5k–16k`) | **87.6 / 128.6 / 154.2 / 159.2** | **6.90 GiB** | **3.35× at C8** |

Adding `MTP n=2` on top of the 8 GiB MoE cache (`--moe-cache-mib 3584`) dropped 8-prompt median decode from `98.2` → `88.1 tok/s` ([bench/8gib-moecache-ablation/](bench/8gib-moecache-ablation/)) because speculative verification increased expert cache misses; keep `MTP` off under the 8 GiB cap.

---

## Remaining GB10 follow-up (deferred)

No GB10 was attached to this run. On a 128 GB unified-memory GB10, MoE expert caching buys nothing (shared memory pool), and porting Betelgeuse (`x86_64` SM86) to `aarch64` SM121 is not justified given stock `llama.cpp + MTP n=2` led on x86_64. The one open GB10 experiment worth running is **`GSQ-RCO Q3_K`** (`14.07 GiB` scalar 3.50 bpw) + embedded `MTP n=2` on stock `llama.cpp` against `UD-IQ4_XS + MTP n=2` (`91.4` C1 / `210.9` C8).
