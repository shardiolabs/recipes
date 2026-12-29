# Qwen4-35B-A3B GSQ-RCO (Q3_K_XXS / IQ3_XXS) on llama.cpp, 16 GiB

Measured through published Keystone 0.5.7 on an **NVIDIA GeForce RTX 4090 Laptop 16 GB** (`14.7 GiB` Keystone managed discrete GPU ceiling) using stock `llama.cpp` `1.2.0-dev` (`5c9cd37`, `b13639`) with native `ple_file` (`--ple`) and `--lazy-mode on`.

ISTA-DASLab's scalar **`GSQ-RCO Q3_K_XXS`** (`3.00 bpw`, `12.07 GiB` GPU weights) upgrades the 16 GiB quality tier over `UD-IQ2_S` (`239/250` GSM8K, `15.17 GiB`): it scores **243/250 (97.2%) GSM8K** and **29/30 Tools** (0 truncations, 0 errors), gets `19 * 21 = 399` right even with thinking off, prefills at **4,831 tok/s at 16k** with zero `--lazy-mode on` NVMe stall, and fits inside `14.7 GiB` both at **4×16k (`247.9 tok/s` C4, `13.74 GiB`)** and at **1×32k + embedded MTP `n=2` (`141.1 tok/s` code C1 / `131.1 tok/s` 8-prompt diverse screen, `13.67 GiB`)**.

![Qwen4-35B-A3B GSQ-RCO on 16 GiB summary](bench/summary/summary-wide-dark.png)

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (14.7 GiB Keystone managed limit), 61 GiB RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver 620.70.10, CUDA 13.5 |
| Engine | llama.cpp `llama-server` `1.2.0-dev`, commit `5c9cd37` (`b13639`), `-DGGML_CUDA=ON` |
| Model | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at `38e9fe264223145a2c0b52e77d569da0a1161e9f` (`Q3_K_XXS` `13.47 GiB` / `12.07 GiB` on GPU, or `IQ3_XXS` `14.47 GiB` / `13.07 GiB` on GPU) + shared `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`20.27 GiB` PLE streamed on demand) |
| Keystone | `0.5.7` (official `keystone-0.5.7-linux-x86_64.tar.gz`), `keystone start standalone` |
| Measured | 2026-12-23 (`shardiolabs-bench`, `--replay-probes` contract, pinned `GSM8K-250` + `Tools-30`) |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-gsq-q3kxxs-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-gsq-q3kxxs-16gib
```

## Variants

| Manifest | Quant | Layout / Spec | Code C1, 3 prompts (tok/s) | Concurrency (tok/s) | Prefill @ 16k | Peak VRAM | When to pick |
|---|---|---|---:|---:|---:|---:|---|
| [deployment.yaml](deployment.yaml) | `GSQ-RCO Q3_K_XXS` (scalar 3.00 bpw) | `4×16k`, Q8 KV | **103.2** (101.6–104.2) | **247.9** C4 (`165.1` C2) | **4,831 tok/s** | **13.74 GiB** | **Default 16 GiB GSQ pick:** concurrent multi-user serving + fast prefill |
| [deployment-mtp2.yaml](deployment-mtp2.yaml) | `GSQ-RCO Q3_K_XXS` (scalar 3.00 bpw) | `1×32k`, Q8 KV, **MTP `n=2`** | **141.1** (130.5–145.0; `147.1`/stream, $\tau=2.30$; `131.1` 8-prompt diverse screen) | — | 4,394 tok/s | **13.67 GiB** | **Fastest 16 GiB GSQ single-stream** (+37% code C1, flat `129.7–144.4 tok/s` to 30k) |
| [deployment-iq3xxs.yaml](deployment-iq3xxs.yaml) | `GSQ-RCO IQ3_XXS` (mixed IQ 3.25 bpw) | `1×32k`, Q8 KV | **102.5** (101.5–102.8) | — | 4,380 tok/s | **14.06 GiB** | **Highest agentic-coding quality of the Qwen4-35B-A3B GSQ 16 GiB variants** ([OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) **#29 / 60.35** vs. `Q3_K_XXS` #52 / 49.10) when `1×32k` fits without MTP (`+MTP n=2` hits `14.65 GiB`, tight on 14.7 GiB cap) |

For maximum 8-stream C8 throughput on 16 GiB (`345 tok/s` C8 at `8×32k`), see [llamacpp/qwen4-35b-a3b-iq2s-16gib](../qwen4-35b-a3b-iq2s-16gib/) (`deployment-iq1s-8x32k.yaml`). Note: `Q3_K_XXS` at `8×16k` runs at `299.6 tok/s` C8 directly on `llama-server` (`14.92 GiB`, [raw JSON](../../comparisons/qwen4-35b-a3b-betelgeuse-vs-llamacpp/bench/16gib-gsq-q3kxxs/2a4-q3kxxs-c8-bench.json)), which sits `0.22 GiB` above Keystone's `14.7 GiB` managed discrete 16 GB ceiling — `4×16k` (`13.74 GiB`) keeps ~1 GiB of headroom.

## Run it

```bash
keystone engine add /home/me/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-gsq-q3kxxs-16gib --wait
```

For fast single-stream (`1×32k + MTP n=2`):

```bash
keystone deploy model --file llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/deployment-mtp2.yaml
keystone start deployment qwen4-35b-a3b-gsq-q3kxxs-16gib-mtp2 --wait
```

## Measured through Keystone 0.5.7

| Metric | `Q3_K_XXS` `4×16k` | `Q3_K_XXS` `1×32k + MTP n=2` | `IQ3_XXS` `1×32k` |
|---|---|---|---|
| Decode, `0.5k / 2k / 8k / 16k (/ 30k)` (tok/s) | 103.3 / 103.6 / 99.5 / 100.6 | **136.0 / 131.1 / 144.4 / 133.3 / 129.7** | 106.1 / 101.1 / 100.6 / 102.3 / 102.7 |
| Prefill, `0.5k / 2k / 8k / 16k (/ 30k)` (tok/s) | **2,397 / 3,794 / 4,838 / 4,831** | 2,113 / 3,385 / 4,260 / 4,394 / 4,368 | 2,143 / 3,046 / 4,128 / 4,380 / 4,382 |
| TTFT, `0.5k / 2k / 8k / 16k (/ 30k)` (s) | 0.22 / 0.54 / 1.66 / 3.31 | 0.24 / 0.60 / 1.88 / 3.66 / 6.90 | 0.24 / 0.67 / 1.94 / 3.65 / 6.89 |
| Concurrency `C1 / C2 / C4` (512 tok, 3 rounds, `prompts-workloads.json`; C1 = 3 code prompts, C2/C4 mix code/math/prose) | **103.2 / 165.1 / 247.9** (per stream: 106.0 / 86.1 / 65.6) | **141.1** code C1 (`147.1`/stream, $\tau=2.30$) | 102.5 code C1 (`105.4`/stream) |
| Peak GPU VRAM (`llama-server`) | **13.74 GiB** | **13.67 GiB** | **14.06 GiB** |

Full `shardiolabs-bench` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/results-mtp2.json](bench/results-mtp2.json) · [bench/results-iq3xxs.json](bench/results-iq3xxs.json).

![Context decode speed across 16 GiB GSQ-RCO variants](bench/charts/context-decode_tps.png)

![Prompt processing speed across 16 GiB GSQ-RCO variants](bench/charts/context-prompt_tps.png)

## Serving contract

Checked 2026-12-23 through Keystone 0.5.7 with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 13000` on `4×16k` / `--retrieval-tokens 28000` on `1×32k`, `--replay-probes`). All three manifests pass **6/6 core checks**, **correct `thinking_off` arithmetic (`19 * 21 = 399`)**, **branched prefix truncate-and-restore replay (`exact_match: true`)**, and **sustained long-context coherence (`unique_4gram_ratio: 1.0`)**:

| Manifest | Core | `thinking_off` `19*21` | Cached prompt tokens, turn 2 / 3 | TTFT, cold → cached | Retrieval | Branched replay | Coherence | Raw |
|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | **6/6** | **399 (pass)** | 99.7% / 99.8% | 1.73 → 0.17 s | pass @ `12,909` tok | pass (`exact_match`) | pass (`4-gram: 1.0`) | [JSON](bench/contract/deployment.json) |
| [deployment-mtp2.yaml](deployment-mtp2.yaml) | **6/6** | **399 (pass)** | 99.7% / 99.8% | 1.88 → 0.17 s | pass @ `27,849` tok | pass (`exact_match`) | pass (`4-gram: 1.0`) | [JSON](bench/contract/deployment-mtp2.json) |
| [deployment-iq3xxs.yaml](deployment-iq3xxs.yaml) | **6/6** | **399 (pass)** | 99.7% / 99.8% | 1.94 → 0.17 s | pass @ `27,849` tok | pass (`exact_match`) | pass (`4-gram: 1.0`) | [JSON](bench/contract/deployment-iq3xxs.json) |

- **Optional probes (`3/4` pass on all three manifests):** `stop_clipping`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival` fails as expected on `llama-server`, which clamps `temperature: -5.0` to greedy and returns HTTP 200 instead of 400.

## Accuracy

Measured through Keystone 0.5.7 (`Q3_K_XXS` `4×16k`, `ngram-Q8_0.gguf` via `ple_file` + `--lazy-mode on`, `temperature: 0`, `max_tokens: 2048`) with [eval_accuracy.py](../../tools/chat-accuracy/):

- **GSM8K-250:** **243/250 (97.2%)** (`0` truncated, `0` errors) — **+4 questions** over `UD-IQ2_S` (`239/250`, `95.6%`) ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)). *(A direct `llama-server` `8×16k` screen on the same checkpoint scored `244/250`, [raw JSON](../../comparisons/qwen4-35b-a3b-betelgeuse-vs-llamacpp/bench/16gib-gsq-q3kxxs/accuracy-8x16k-direct/gsm8k.json).)*
- **Tools-30:** **29/30 (96.7%)** (`0` markup leaks, `0` truncated, `0` errors; missed only `schedule_meeting`, matching every other Qwen4-35B-A3B tier) ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
- Using `ngram-Q8_0.gguf` (`20.27 GiB`) instead of `ngram-BF16.gguf` (`38.15 GiB`) saved 18 GiB of disk with no measurable quality loss on GSM8K-250 / Tools-30 and no cold-prefill penalty (`4,831 tok/s` at 16k).
