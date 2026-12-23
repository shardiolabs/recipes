# Raw Benchmark Evidence (`Betelgeuse v0.10.1` vs. Stock `llama.cpp`)

All raw JSON outputs and OOM log excerpts supporting [comparisons/qwen4-35b-a3b-betelgeuse-vs-llamacpp/README.md](../README.md). Every run executed on the same **RTX 4090 Laptop 16 GB** (`x86_64`, SM89, CUDA 13.5, `61 GiB` RAM) with `temperature: 0`, `seed: 42`, `max_tokens: 512`, and thinking on. Local host paths and loopback ports are redacted to `<HOME>` and `<host>`.

## Directory index

### `12gib-ud-iq1s/` (11,549 MiB / 11.28 GiB free-VRAM pin, 8 prompts: 2 code / 2 math / 2 prose / 2 agentic)
- `1a-nospec.json` — Stock `llama.cpp 1.2.0-dev` (`5c9cd37`, `b13639`), `UD-IQ1_S`, `-c 32768`, no speculation (`120.25 tok/s`).
- `1b-mtp2.json` — Stock `llama.cpp`, `UD-IQ1_S`, `--spec-type draft-mtp --spec-draft-n-max 2` (`148.84 tok/s`, $\tau = 2.20$).
- `1b2-mtp3.json` — Stock `llama.cpp`, `UD-IQ1_S`, `--spec-type draft-mtp --spec-draft-n-max 3` (`139.32 tok/s`, $\tau = 2.49$).
- `1c-sagittarius-dflash2.json` — Stock `llama.cpp`, `UD-IQ1_S`, `--spec-type draft-dflash2` + `Sagittarius-A` MXFP4 `n=7` (`115.47 tok/s`, $\tau = 2.15$).
- `1c2-sag-n3.json` — Stock `llama.cpp`, `UD-IQ1_S`, `Sagittarius-A` `n=3` (`118.31 tok/s`, $\tau = 2.00$).
- `1c3-sag-n7-p03.json` / `1c4-sag-n7-p05.json` — Stock `llama.cpp`, `UD-IQ1_S`, `Sagittarius-A` `n=7` with `--spec-draft-p-min 0.3` (`93.33 tok/s`) and `0.5` (`94.89 tok/s`).
- `1d-unsloth-dflash2-q4km.json` / `1e-unsloth-dflash2-q80.json` — Stock `llama.cpp`, `UD-IQ1_S`, Unsloth DFlash2 (`3260a77`) `Q4_K_M` (`113.13 tok/s`) and `Q8_0` (`112.78 tok/s`).
- `4b1-bel-nospec.json` — `bel-server v0.10.1`, `UD-IQ1_S`, `-c 32768`, no speculation (`111.27 tok/s`).
- `4b2-bel-dflash2-batched.json` — `bel-server v0.10.1`, `UD-IQ1_S`, `--spec-type draft-dflash2 --spec-draft-adaptive --spec-verify batched` + `Sagittarius-A` (`129.01 tok/s`, $\tau = 2.46$).
- `4b3-bel-contract.json` — `verify_chat_contract.py --prefix-cache-tokens 8192 --retrieval-tokens 16000 --replay-probes` against `bel-server v0.10.1` (`UD-IQ1_S`).

### `16gib-gsq-q3kxxs/` (16 GiB full GPU, `GSQ-RCO Q3_K_XXS` + `ngram-Q8_0.gguf` via `--ple` + `--lazy-mode on`)
- `2a1-q3kxxs-nospec.json` — 8-prompt screen, stock `llama.cpp`, no speculation (`99.4 tok/s`).
- `2a2-q3kxxs-mtp2.json` — 8-prompt screen, stock `llama.cpp`, `MTP n=2` (`131.1 tok/s`, $\tau = 2.24$).
- `2a3-q3kxxs-dflash2.json` — 8-prompt screen, stock `llama.cpp`, `Sagittarius-A` `n=7` (`97.19 tok/s`, $\tau = 2.15$).
- `2a4-q3kxxs-c8-bench.json` — Direct `llama-server` `8×16k` C8 check (`299.6 tok/s` C8 agg, `14.92 GiB` peak — exceeds Keystone's `14.7 GiB` 16 GB ceiling, motivating the `4×16k` recipe).
- `2a4-q3kxxs-contract.json` — Direct `llama-server` `8×16k` contract check (`6/6` + `--replay-probes`).
- `accuracy-8x16k-direct/{gsm8k,tools,method}.json` — Direct `llama-server` `8×16k` accuracy screen (`244/250` GSM8K, `29/30` Tools).

### `gsq-iq3xxs/` (16 GiB full GPU & 12 GiB cap, `GSQ-RCO IQ3_XXS` + `ngram-Q8_0.gguf`)
- `2b1-stock-nospec.json` — 16 GiB full GPU, stock `llama.cpp`, no speculation (`108.14 tok/s`).
- `2b2-stock-mtp2.json` — 16 GiB full GPU, stock `llama.cpp`, `MTP n=2` (`138.30 tok/s`, `14.65 GiB`).
- `2b3-bel-16g.json` — 16 GiB full GPU, `bel-server v0.10.1`, `Sagittarius-A` adaptive+batched (`127.04 tok/s`, `14.63 GiB`).
- `2b4-bel-12g.json` — 12 GiB cap, `bel-server v0.10.1` `--moe-cache-mib 4096` (failed with CUDA OOM).
- `2b4b-bel-12g-c3072.json` — 12 GiB cap, `bel-server v0.10.1` `--moe-cache-mib 3072 -c 4096` (`74.37 tok/s`, `10.7 GiB`).
- `2b5-stock-12g.json` — 12 GiB cap, stock `llama.cpp` `--cpu-moe --moe-cache-mib 6144 --moe-cache-cpu-share 0 -c 16384 + MTP n=2` (`79.53 tok/s`, `8.8 GiB`).

### `8gib-moecache-ablation/` (7,455 MiB / 7.28 GiB free-VRAM pin, `UD-IQ1_S`)
- `4a1-static.json` — Static `--n-cpu-moe 16` reference (`38.2 tok/s`).
- `4a2-moecache-4096.json` — Dynamic `--cpu-moe --moe-cache-mib 4096 --moe-cache-cpu-share 0` (`98.2 tok/s`).
- `4a4-moecache-mtp2.json` — Dynamic `--moe-cache-mib 3584` + `MTP n=2` (`88.1 tok/s`, demonstrating the MoE-cache miss regression with MTP).
- `4a5-moecache-4608.json` — Dynamic `--moe-cache-mib 4608 --moe-cache-cpu-share 0` (`101.6 tok/s`, 8-prompt screen prior to Keystone `0.5.7` promotion).

### `oom-logs/`
- `bel-12g-gsq-iq3xxs-cache4096-oom.log` — Scrubbed tail showing the `511.5 MiB` CUDA allocation failure under `--moe-cache-mib 4096`.
- `bel-12g-ud-iq1s-np8-oom.log` — Scrubbed tail showing the `200.6 MiB` CUDA allocation failure under `-np 8` (`8×16k`).

## Keystone `0.5.7` full-sweep artifacts
End-to-end Keystone `0.5.7` `shardiolabs-bench`, contract, and accuracy artifacts live in their respective recipe directories:
- [llamacpp/qwen4-35b-a3b-iq1s-8gib/bench/](../../../llamacpp/qwen4-35b-a3b-iq1s-8gib/bench/)
- [llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k/bench/](../../../llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k/bench/)
- [llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/bench/](../../../llamacpp/qwen4-35b-a3b-gsq-q3kxxs-16gib/bench/)
