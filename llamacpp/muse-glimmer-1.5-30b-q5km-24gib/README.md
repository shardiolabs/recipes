# Muse-Glimmer-1.5-30B Unsloth UD-Q5_K_M + DFlash-2 on llama.cpp (24–32 GiB All-GPU)

All-GPU `24–32 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **Unsloth's `UD-Q5_K_M`** GGUF (`17.88 GiB`, OpenEvals Local LLM Leaderboard **#7 / 74.15 index**: `69.9` DeepSWE, `78.4` Terminal-Bench 2.1 — the #1 all-GPU ≤24 GiB checkpoint on the leaderboard, `+2.2 pts` over NVFP4 vLLM) paired with a GPU-resident **DFlash-2** drafter and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp` through published **Keystone `0.6.0`**.

All `52/52` target layers, the DFlash-2 drafter, and **`2 × 32k` (`65,536` total) `Q8_0` KV cache** fit inside **`20.64 GiB` sampled peak VRAM** (`21,134 MiB`, zero CPU offload) — sitting `1.44 GiB` below Keystone's default `22.08 GiB` managed ceiling on 24 GiB GPUs (and leaving `8.80 GiB` managed / `11.36 GiB` raw headroom on 32 GiB GPUs for higher concurrency or longer context), delivering **`166 tok/s` C1 / `184 tok/s` C2 aggregate** (`263.4` C2 peak), **`658.7 tok/s` median (`821.3` peak)** on code edits, **`242/250` (`96.8%`) GSM8K-250**, and **`30/30` (`100%`) Tools-30**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-q5km-24gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-q5km-24gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (published `keystone-0.6.0-linux-x86_64.tar.gz`, `keystone start standalone`) |
| Engine | `llama.cpp 1.2.0-dev` (`237d044`, CUDA `12.8`, SM120a) |
| Checkpoint | [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) @ `3fd47b689ebdc2e160b537717cae869a85e1811a` (`Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf`, `17.88 GiB`, Apache 2.0) |
| Drafter | [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) @ `3fd47b689ebdc2e160b537717cae869a85e1811a` (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `1.75 GiB`, Apache 2.0) |
| Hardware measured | Projected `24–32 GiB` discrete fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition `96 GB`, driver `580.65.06`, Ubuntu 24.04.3; `20.64 GiB` sampled peak VRAM; declares `gpu: 21.5GiB, ram: 8GiB`) |
| Context & concurrency | `2 × 32,768` (`65,536` total, `Q8_0` KV cache), text-only, chained `--spec-type ngram-mod,draft-dflash` |
| Measured | `2026-12-25` |

## Quickstart

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --revision 3fd47b689ebdc2e160b537717cae869a85e1811a --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

# Replace /home/me/drafters in deployment.yaml with your local drafter directory before deploying:
keystone deploy model --file llamacpp/muse-glimmer-1.5-30b-q5km-24gib/deployment.yaml --activate --wait
```

## Measured through Keystone 0.6.0

| Metric | Value |
|---|---|
| Context sweep decode (`0.5k / 1k / 2k / 4k / 8k / 16k / 30k`) | **`1,120 / 1,107 / 1,094 / 785 / 768 / 700 / 686 tok/s`** |
| Context sweep prefill (`0.5k / 2k / 8k / 16k / 30k`) | `3,000 / 3,447 / 3,861 / 3,932 / 3,867 tok/s` (`7.82 s` TTFT @ 30k) |
| Workloads (`prompts-workloads.json`) `C1 / C2` aggregate | **`166`** (`137–186`, `172`/stream, $\tau=3.51$) / **`184 tok/s`** (`140–263`, `95.7`/stream, $\tau=2.93$) |
| Code Edits (`prompts-code-edits.json`) `C1` | **`658.7 tok/s`** median (`185.9–821.3` peak) |
| Peak GPU VRAM | **`20.64 GiB`** (`21,134 MiB` sampled across `bench/results.json`) |

Full `shardiolabs-bench` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/code-edits/results.json](bench/code-edits/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract & Accuracy

- **Serving contract ([`bench/contract/deployment.json`](bench/contract/deployment.json)):** `4/6` core checks pass (`thinking_on`, `tool_call`, `json_schema`, and `12k` retrieval `ORBIT-9481-COBALT` in `3.04 s` TTFT PASS; **`thinking_off` and `prefix_cache` FAIL** because the harness ran `--thinking-off-mode enable_thinking`, which does not suppress `<thought>` on Muse-Glimmer — `prefix_cache` recorded **`99.73%`** cached-token hit rate and **`8.72×`** TTFT speedup `2.16 s → 0.25 s` before hitting the 128-token turn-2 cap inside `<thought>`). **`5/9` probes PASS** (all **`5/5` coding-agent tool probes PASS**; `stop_clipping`, `prestream_error_survival`, `branched_prefix_replay`, and `long_context_coherence` fail — the last two for the same `enable_thinking` token-cap reason).
- **GSM8K-250 ([`bench/accuracy/gsm8k.json`](bench/accuracy/gsm8k.json)):** **`242/250` (`96.8%`)**, `2` truncated, `0` errors.
- **Tools-30 ([`bench/accuracy/tools.json`](bench/accuracy/tools.json)):** **`30/30` (`100.0%`)**, `0` markup leaks, `0` errors.
