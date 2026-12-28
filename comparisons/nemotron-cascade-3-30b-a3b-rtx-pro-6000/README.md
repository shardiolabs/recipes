# Nemotron-Labs Cascade-3 30B-A3B — Full 4-Engine, 7-Tier Qualification (RTX PRO 6000 Blackwell)

Complete Shardio Labs / Keystone `0.5.0` qualification of **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** (`NemotronHForCausalLM`, 31.58B total / ~3B active parameters, 52 layers: 23 Mamba-2, 23 MoE with 128 routed + 1 shared expert, 6 GQA 16:1 attention layers, `hidden_size=2688`, `moe_intermediate_size=1856`, 1M native context, OpenMDW-1.1) across **all four inference engines** and **all seven GPU VRAM tiers (`8` to `80+ GiB`)** — 14 measured recipes, **all `6/6` serving-contract PASS**, zero `trust_remote_code`.

Measured `2026-12-20` on 1× NVIDIA RTX PRO 6000 Blackwell Server Edition `96 GB` (`97,887 MiB`, SM120, 16 vCPUs, 141 GiB host RAM, Ubuntu 22.04.5 LTS, Driver `595.91.07`, CUDA `13.0`) through **Keystone `0.5.0`** using `shardiolabs-bench 0.3.1`, `tools/chat-contract`, and `tools/chat-accuracy`.

---

## Executive Recommendations by VRAM Tier

| VRAM Tier | Best Single-Stream (`C1`) | Best Multi-Stream / Long-Context (`C4`–`C8`) | Key Tradeoff |
|---|---|---|---|
| **8 GiB** | [`llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-8gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-8gib/) (`152–135 tok/s`, `6.10 GiB` VRAM) | — *(single-stream offload)* | All 23 MoE blocks in host RAM (`~16 GiB` RAM), full Mamba/Attn trunk + `1×32k` KV on GPU (`44.85×` prefix cache). |
| **12 GiB** | [`llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-12gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-12gib/) (`197–179 tok/s`, `10.52 GiB` VRAM) | — *(single-stream offload)* | 12 of 23 MoE blocks on GPU (`--n-cpu-moe 24`), `~10 GiB` host RAM, `30.87×` prefix cache. |
| **16 GiB** | [`llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib/) (`282–238 tok/s`, `14.31 GiB` VRAM) | — *(single-stream offload)* | 19 of 23 MoE blocks on GPU (`--n-cpu-moe 10`), `~4 GiB` host RAM, `20.84×` prefix cache. |
| **24 GiB** | [`llamacpp/nemotron-cascade-3-30b-a3b-q5-24gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-q5-24gib/) (`308–268 tok/s`, `23.10 GiB`, `3.5 s` start) | [`tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib`](../../tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib/) (**`848 tok/s` C4**, `20.21 GiB`, `10.9 s` start) · [`vllm/...-nvfp4-24gib`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-24gib/) (`637 tok/s` C4, `65k` ctx) | TensorFold wins 24 GiB headroom + C4 (`848 tok/s`); llama.cpp Q5_0 wins C1 + accuracy (`29/30` Tools); vLLM NVFP4 gives flat `60k` decode (`224 tok/s`, trim `kv_cache` on strict `24.0 GiB` cards); SGLang 24 GiB serializes C1–C4 at `267 tok/s` (`max_mamba_cache_size: 8`). |
| **32 GiB** | [`llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib/) (`294–261 tok/s`, `25.50 GiB`, `3.8 s` start) | [`sglang/nemotron-cascade-3-30b-a3b-nvfp4-32gib`](../../sglang/nemotron-cascade-3-30b-a3b-nvfp4-32gib/) (**`1,075 tok/s` C8**, `28.89 GiB`) · [`vllm/...-nvfp4-32gib`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-32gib/) (**`967 tok/s` C8**, flat `229–213 tok/s` to `110k`) | **SGLang NVFP4** is the suite's peak aggregate throughput leader (`1,075 tok/s` C8, `15.62×` Radix Cache) for `≤16k` prompts; **vLLM NVFP4** stays flat across `0.5k–110k` (`213 tok/s` at `110k` vs SGLang's `92 tok/s`). |
| **48 GiB** | [`sglang/nemotron-cascade-3-30b-a3b-fp8-48gib`](../../sglang/nemotron-cascade-3-30b-a3b-fp8-48gib/) (`231 tok/s` @ `0.5k`, **`796 tok/s` C8**, `41.43 GiB`) | [`vllm/nemotron-cascade-3-30b-a3b-fp8-48gib`](../../vllm/nemotron-cascade-3-30b-a3b-fp8-48gib/) (`209–195 tok/s` flat to `110k`, **`738 tok/s` C8**, `39.62 GiB`) | Calibrated ModelOpt FP8 scores highest on GSM8K (`236/250`, `94.4%`) and runs on Hopper/Ada/Blackwell alike. |
| **80+ GiB** | [`sglang/nemotron-cascade-3-30b-a3b-bf16-80gib`](../../sglang/nemotron-cascade-3-30b-a3b-bf16-80gib/) (`179 tok/s` @ `0.5k`, **`489 tok/s` C8**, `69.94 GiB`) | [`vllm/nemotron-cascade-3-30b-a3b-bf16-80gib`](../../vllm/nemotron-cascade-3-30b-a3b-bf16-80gib/) (`172–161 tok/s` flat to `110k`, **`481 tok/s` C8**, `70.19 GiB`) | Unquantized upstream BF16 with `>1.08M–1.26M` BF16 KV tokens and `131k` per-request context. |

---

## Master Results Matrix (All 14 Measured Recipes)

All recipes measured through Keystone `0.5.0` (`shardiolabs-bench 0.3.1`, `temperature=0`, `3` runs/point @ `128` output tokens for context sweep, `3` rounds @ `512` output tokens for concurrency).

| Recipe | Engine | Format / Checkpoint | Idle / Peak VRAM | Context (`Cmax`) | Decode (`0.5k` → max) | Peak Prefill | Concurrency Agg (tok/s) | Startup | Contract | Prefix Cache (`8k`) | Retrieval |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---|
| [`llamacpp/...-mxfp4-8gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-8gib/) | llama.cpp `1.2.0-dev` | FiskQ-MXFP4 (`15.94 GiB`, `--cpu-moe`) | `6.03` / **`6.10 GiB`** | `32k` (`C1`) | `152` → `135` (`30k`) | `1,781` | `C1`: `129` | `2.9 s` | `6/6` | `99.76%` (**`44.85×`**) | `29.7k` (`19.6 s`) |
| [`llamacpp/...-mxfp4-12gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-12gib/) | llama.cpp `1.2.0-dev` | FiskQ-MXFP4 (`--n-cpu-moe 24`) | `10.46` / **`10.52 GiB`** | `32k` (`C1`) | `197` → `179` (`30k`) | `2,655` | `C1`: `180` | `3.2 s` | `6/6` | `99.76%` (**`30.87×`**) | `29.7k` (`11.8 s`) |
| [`llamacpp/...-mxfp4-16gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib/) | llama.cpp `1.2.0-dev` | FiskQ-MXFP4 (`--n-cpu-moe 10`) | `14.25` / **`14.31 GiB`** | `32k` (`C1`) | `282` → `238` (`30k`) | `4,574` | `C1`: `258` | `3.1 s` | `6/6` | `99.76%` (**`20.84×`**) | `29.7k` (`5.97 s`) |
| [`tensorfold/...-mlx-4bit-24gib`](../../tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib/) | TensorFold `1.4.7` | MLX-4bit (`16.57 GiB`, `--no-drafts`) | `20.20` / **`20.21 GiB`** | `32k` (`C4`) | `302` → `282` (`30k`) | `25,514` | `C1`: `299` · `C2`: `536` · **`C4`: `848`** | `10.9 s` | `6/6` | `99.59%` (`6.85×`) | `29.7k` (`1.26 s`) |
| [`llamacpp/...-q5-24gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-q5-24gib/) | llama.cpp `1.2.0-dev` | FiskQ-Q5_0 (`20.32 GiB`, all GPU) | `23.04` / **`23.10 GiB`** | `32k` (`C4`) | **`308`** → `268` (`30k`) | `13,586` | `C1`: `302` · `C2`: `454` · `C4`: `618` | `3.5 s` | `6/6` | `99.76%` (`12.64×`) | `29.7k` (`2.24 s`) |
| [`sglang/...-nvfp4-24gib`](../../sglang/nemotron-cascade-3-30b-a3b-nvfp4-24gib/) | SGLang `1.0.1` | ModelOpt NVFP4 (`18.90 GiB`, Triton attn) | `22.55` / **`23.76 GiB`** | `65k` (`C4`*) | `269` → `132` (`60k`) | **`53,846`** | `C1`: `267` · `C2`: `266` · `C4`: `267`* | `37 s` | `6/6` | `98.79%` (`6.49×`) | `59.4k` (`2.37 s`) |
| [`vllm/...-nvfp4-24gib`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-24gib/) | vLLM `0.35.0` | ModelOpt NVFP4 (`18.90 GiB`) | `22.24` / **`24.15 GiB`**† | `65k` (`C4`) | `228` → **`224`** (`60k`) | `53,516` | `C1`: `229` · `C2`: `381` · `C4`: `637` | `98 s` | `6/6` | `97.32%` (`4.7×`) | `59.4k` (`1.56 s`) |
| [`llamacpp/...-q5xl-32gib`](../../llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib/) | llama.cpp `1.2.0-dev` | FiskQ-Q5_0_XL (`22.73 GiB`, all GPU) | `25.44` / **`25.50 GiB`** | `32k` (`C4`) | `294` → `261` (`30k`) | `13,198` | `C1`: `293` · `C2`: `438` · `C4`: `586` | `3.8 s` | `6/6` | `99.76%` (`13.14×`) | `29.7k` (`2.36 s`) |
| [`vllm/...-nvfp4-32gib`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-32gib/) | vLLM `0.35.0` | ModelOpt NVFP4 (`18.90 GiB`) | `25.25` / **`27.15 GiB`** | `131k` (`C8`) | `229` → **`213`** (`110k`) | `53,234` | `C1`: `234` · `C4`: `637` · **`C8`: `967`** | `195 s`‡ | `6/6` | `97.32%` (`5.08×`) | `116.6k` (`4.05 s`) |
| [`sglang/...-nvfp4-32gib`](../../sglang/nemotron-cascade-3-30b-a3b-nvfp4-32gib/) | SGLang `1.0.1` | ModelOpt NVFP4 (`18.90 GiB`, Triton attn) | `28.27` / **`28.89 GiB`** | `131k` (`C8`) | `254` → `92` (`110k`) | `52,758` | `C1`: `256` · `C4`: `663` · **`C8`: `1,075`** | `266 s`‡ | `6/6` | `98.79%` (**`15.62×`**) | `116.6k` (`7.59 s`) |
| [`vllm/...-fp8-48gib`](../../vllm/nemotron-cascade-3-30b-a3b-fp8-48gib/) | vLLM `0.35.0` | ModelOpt FP8 (`31.05 GiB`) | `39.12` / **`39.62 GiB`** | `131k` (`C8`) | `209` → **`195`** (`110k`) | `39,132` | `C1`: `212` · `C4`: `516` · `C8`: `738` | `140 s` | `6/6` | `97.32%` (`6.24×`) | `116.6k` (`4.81 s`) |
| [`sglang/...-fp8-48gib`](../../sglang/nemotron-cascade-3-30b-a3b-fp8-48gib/) | SGLang `1.0.1` | ModelOpt FP8 (`31.05 GiB`, Triton attn) | `40.80` / **`41.43 GiB`** | `131k` (`C8`) | `231` → `89` (`110k`) | `45,656` | `C1`: `231` · `C4`: `527` · **`C8`: `796`** | `101 s` | `6/6` | `98.79%` (`10.0×`) | `116.6k` (`7.74 s`) |
| [`vllm/...-bf16-80gib`](../../vllm/nemotron-cascade-3-30b-a3b-bf16-80gib/) | vLLM `0.35.0` | Upstream BF16 (`58.84 GiB`) | `68.56` / **`70.19 GiB`** | `131k` (`C8`) | `172` → **`161`** (`110k`) | `31,235` | `C1`: `173` · `C4`: `363` · `C8`: `481` | `588 s`‡ | `6/6` | `97.32%` (`6.88×`) | `116.6k` (`5.56 s`) |
| [`sglang/...-bf16-80gib`](../../sglang/nemotron-cascade-3-30b-a3b-bf16-80gib/) | SGLang `1.0.1` | Upstream BF16 (`58.84 GiB`, Triton attn) | `69.32` / **`69.94 GiB`** | `131k` (`C8`) | `179` → `80` (`110k`) | `37,357` | `C1`: `178` · `C4`: `360` · **`C8`: `489`** | `51 s` (warm) | `6/6` | `98.79%` (`8.58×`) | `116.6k` (`8.23 s`) |

\* `sglang-nvfp4-24gib` pins `--max-mamba-cache-size 8` and `cuda_graphs: {prefill: false, decode: true}` to stay under `24.0 GiB`, which serializes concurrent requests to `1` active Mamba slot (`~267 tok/s` across C1–C4).
† `vllm-nvfp4-24gib` idles at `22.24 GiB` (`22,775 MiB`) and peaked at `24.15 GiB` during `60k` prompts on a 96 GiB host; on strict `24.0 GiB` cards reduce `kv_cache` to `512MiB` or `context_length` to `32768`.
‡ First-run cold Triton/CUDA JIT compile time; subsequent warm starts are `37–100 s`.

---

## Canonical Accuracy Gate (All Formats)

Measured through Keystone `0.5.0` with `tools/chat-accuracy` (`temperature=0`, `max_tokens=8192`). All six quantized and baseline formats clear the Shardio Labs accuracy gate with **zero tool-call format leaks** and **zero request errors**:

| Format / Checkpoint | Engine Measured | Pinned Revision | Size | GSM8K-250 | GSM8K Trunc | Tools-30 | Tool Leaks | Artifacts |
|---|---|---|---:|---:|---:|---:|---:|---|
| Upstream **BF16** (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) | vLLM `0.35.0` | `69f8b672` | `58.84 GiB` | `230/250` (`92.0%`) | `7` | `25/30` (`83.3%`) | `0` | [`vllm/...-bf16-80gib/bench/accuracy/`](../../vllm/nemotron-cascade-3-30b-a3b-bf16-80gib/bench/accuracy/) |
| **ModelOpt FP8** (`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-FP8`) | vLLM `0.35.0` | `0677e1c1` | `31.05 GiB` | **`236/250` (`94.4%`)** | `3` | `25/30` (`83.3%`) | `0` | [`vllm/...-fp8-48gib/bench/accuracy/`](../../vllm/nemotron-cascade-3-30b-a3b-fp8-48gib/bench/accuracy/) |
| **ModelOpt NVFP4** (`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`) | vLLM `0.35.0` | `5c79b82e` *(recipes bumped to `5d13b5a0` for `generation_config.json` defaults)* | `18.90 GiB` | `231/250` (`92.4%`) | `7` | `25/30` (`83.3%`) | `0` | [`vllm/...-nvfp4-32gib/bench/accuracy/`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-32gib/bench/accuracy/) |
| **FiskQ-Q5_0_XL** (`0xref/...-FiskQ-GGUF`) | llama.cpp `1.2.0-dev` | `d08ccfad` | `22.73 GiB` | `234/250` (`93.6%`) | `5` | `28/30` (`93.3%`) | `0` | [`llamacpp/...-q5xl-32gib/bench/accuracy/`](../../llamacpp/nemotron-cascade-3-30b-a3b-q5xl-32gib/bench/accuracy/) |
| **FiskQ-MXFP4** (`0xref/...-FiskQ-GGUF`) | llama.cpp `1.2.0-dev` | `d08ccfad` | `15.94 GiB` | `235/250` (`94.0%`) | `6` | **`29/30` (`96.7%`)** | `0` | [`llamacpp/...-mxfp4-16gib/bench/accuracy/`](../../llamacpp/nemotron-cascade-3-30b-a3b-mxfp4-16gib/bench/accuracy/) |
| **MLX-4bit** (`dsif2012/...-MLX-4bit`) | TensorFold `1.4.7` | `5f78366d` | `16.57 GiB` | `227/250` (`90.8%`) | `13` | `25/30` (`83.3%`) | `0` | [`tensorfold/...-mlx-4bit-24gib/bench/accuracy/`](../../tensorfold/nemotron-cascade-3-30b-a3b-mlx-4bit-24gib/bench/accuracy/) |

---

## Multi-Series Comparison Charts

### 1. 24 GiB Four-Engine Showdown (TensorFold vs llama.cpp vs vLLM vs SGLang)

Full report: [bench/24gib-engines/report.html](bench/24gib-engines/report.html) · [bench/24gib-engines/summary.md](bench/24gib-engines/summary.md)

![24 GiB decode vs context](bench/24gib-engines/charts/context-decode_tps.png)
![24 GiB concurrency aggregate](bench/24gib-engines/charts/concurrency-aggregate_tps.png)

### 2. 32 GiB Three-Engine Showdown (vLLM NVFP4 vs SGLang NVFP4 vs llama.cpp Q5_0_XL)

Full report: [bench/32gib-engines/report.html](bench/32gib-engines/report.html) · [bench/32gib-engines/summary.md](bench/32gib-engines/summary.md)

![32 GiB decode vs context](bench/32gib-engines/charts/context-decode_tps.png)
![32 GiB concurrency aggregate](bench/32gib-engines/charts/concurrency-aggregate_tps.png)

### 3. 48 GiB Engine Showdown (vLLM FP8 vs SGLang FP8)

Full report: [bench/48gib-engines/report.html](bench/48gib-engines/report.html) · [bench/48gib-engines/summary.md](bench/48gib-engines/summary.md)

![48 GiB decode vs context](bench/48gib-engines/charts/context-decode_tps.png)
![48 GiB concurrency aggregate](bench/48gib-engines/charts/concurrency-aggregate_tps.png)

### 4. 80+ GiB Engine Showdown (vLLM BF16 vs SGLang BF16)

Full report: [bench/80gib-engines/report.html](bench/80gib-engines/report.html) · [bench/80gib-engines/summary.md](bench/80gib-engines/summary.md)

![80 GiB decode vs context](bench/80gib-engines/charts/context-decode_tps.png)
![80 GiB concurrency aggregate](bench/80gib-engines/charts/concurrency-aggregate_tps.png)

### 5. llama.cpp Tier Scaling (`8` → `12` → `16` → `24` → `32 GiB`)

Full report: [bench/llamacpp-tiers/report.html](bench/llamacpp-tiers/report.html) · [bench/llamacpp-tiers/summary.md](bench/llamacpp-tiers/summary.md)

![llama.cpp decode across VRAM tiers](bench/llamacpp-tiers/charts/context-decode_tps.png)
![llama.cpp concurrency across VRAM tiers](bench/llamacpp-tiers/charts/concurrency-aggregate_tps.png)

### 6. vLLM Precision Scaling (NVFP4 24/32 GiB vs FP8 48 GiB vs BF16 80 GiB)

Full report: [bench/all-vllm-tiers/report.html](bench/all-vllm-tiers/report.html) · [bench/all-vllm-tiers/summary.md](bench/all-vllm-tiers/summary.md)

![vLLM decode across precisions](bench/all-vllm-tiers/charts/context-decode_tps.png)
![vLLM concurrency across precisions](bench/all-vllm-tiers/charts/concurrency-aggregate_tps.png)

---

## Key Engineering Findings

1. **Zero `trust_remote_code` everywhere:** Stock `vLLM 0.35.0` and stock `SGLang 1.0.1` both natively implement `NemotronHForCausalLM`, Cascade-3 reasoning parsers (`nemotron_v3` / `nemotron_3`), and the `qwen3_coder` tool parser. Both published Shardio Labs checkpoints (`shardiolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` and `-FP8`) strip `auto_map` and ship zero Python files.
2. **SGLang `1.0.1` SM120 attention bug & exact workaround:** On SM120 Blackwell, SGLang `1.0.1`'s default attention backend (`flashinfer`/`fa3`) corrupts logits on Cascade-3's 6 GQA 16:1 attention layers (`1/6` contract, garbled tokens), even with Triton MoE or disabled prefill CUDA graphs. Passing **`--attention-backend triton`** restores `6/6` contract across BF16, FP8, and NVFP4 while keeping full CUDA graphs active (`1,075 tok/s` C8 on NVFP4). The tradeoff is linear attention latency scaling past `16k` (e.g. `254 → 92 tok/s` at `110k`), whereas vLLM `0.35.0`'s `FLASH_ATTN` stays nearly flat (`229 → 213 tok/s` at `110k`).
3. **TensorFold `1.4.7` native CUDA fix:** `tensorfold-native` identifies `nemotron_h` alongside Nemotron 3.5 Lightning and aborts with `FileNotFound` looking for `mtp-4bit.safetensors` unless **`--no-drafts`** is passed. With `--no-drafts`, `Cascade-3-MLX-4bit` delivers the lowest 24 GiB VRAM (`20.21 GiB`), fast `10.9 s` startup, `302–282 tok/s` C1, and the fastest 24 GiB concurrency (`848 tok/s` C4).
4. **Why FiskQ (`QK=32`) beats K-quants (`QK_K=256`) on Cascade-3:** Cascade-3's `hidden_size=2688` and `moe_intermediate_size=1856` are divisible by `32` (`QK=32`) but not `256` (`QK_K=256`). Standard K-quants fall back to larger block encodings (`Q4_K_M` balloons to `22.83 GiB`), whereas stock-GGML `FiskQ-MXFP4` (`15.94 GiB`), `FiskQ-Q5_0` (`20.32 GiB`), and `FiskQ-Q5_0_XL` (`22.73 GiB`) fit `8–32 GiB` cleanly and achieve `234–235/250` GSM8K and `28–29/30` Tools.
5. **Calibrated ModelOpt `0.49.0` quantization:** Both `shardiolabs` checkpoints were built with `nvidia-modelopt 0.49.0` (`MAMBA_MOE_NVFP4_CONSERVATIVE_CFG` / `MAMBA_MOE_FP8_CONSERVATIVE_CFG` + `*mixer.gate*` disabled, 256 calibration samples @ `max_len=1024`), preserving all Mamba-2, attention, and router gate layers in lossless BF16. Reproducible script: [`vllm/nemotron-cascade-3-30b-a3b-nvfp4-32gib/convert/quantize_cascade3.py`](../../vllm/nemotron-cascade-3-30b-a3b-nvfp4-32gib/convert/quantize_cascade3.py).
