# Muse-Glimmer-1.5-30B Unsloth Q8_0 + Vision + DFlash-2 on llama.cpp (48 GiB All-GPU)

All-GPU `48 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **Unsloth's `Q8_0`** GGUF (`27.58 GiB`, OpenEvals Local LLM Leaderboard **#6 / 74.95 index**: `69.2` DeepSWE, `80.7` Terminal-Bench 2.1 — the #1 all-GPU ≤48 GiB checkpoint on the leaderboard, `+3.0 pts` over NVFP4 vLLM) with **`Q8_0` vision (`mmproj`, `1.91 GiB`)**, GPU-resident **DFlash-2** drafter, and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp` through published **Keystone `0.6.0`**.

Full `Q8_0` weights, vision projector, DFlash-2 drafter, and **`4 × 64k` (`262,144` total) `Q8_0` KV cache** fit inside **`33.73 GiB` sampled peak VRAM** (`34,542 MiB`) — leaving `>10 GiB` headroom on 48 GiB cards, delivering **`125 / 154 / 219 / 209 tok/s`** median (`262.1` C3 peak) across `C1–C4`, **`607.1 tok/s` median (`769.6` peak)** on code edits, **`242/250` (`96.8%`) GSM8K-250**, and **`30/30` (`100%`) Tools-30**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-q8-48gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-q8-48gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (published `keystone-0.6.0-linux-x86_64.tar.gz`, `keystone start standalone`) |
| Engine | `llama.cpp 1.2.0-dev` (`237d044`, CUDA `12.8`, SM120a) |
| Checkpoint | [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) @ `3fd47b689ebdc2e160b537717cae869a85e1811a` (`Muse-Glimmer-1.5-30B-Q8_0.gguf` `27.58 GiB` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` `1.91 GiB`, Apache 2.0) |
| Drafter | [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) @ `3fd47b689ebdc2e160b537717cae869a85e1811a` (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `1.75 GiB`, Apache 2.0) |
| Hardware measured | Projected `48 GiB` discrete fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition `96 GB`, driver `580.65.06`, Ubuntu 24.04.3; `33.73 GiB` sampled peak VRAM with `mmproj` loaded on text benchmarks; declares `gpu: 36GiB, ram: 12GiB`) |
| Context & concurrency | `4 × 65,536` (`262,144` total, `Q8_0` KV cache), `mmproj` vision loaded (text-only benchmarks recorded), chained `--spec-type ngram-mod,draft-dflash` |
| Measured | `2026-12-25` |

## Quickstart

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --revision 3fd47b689ebdc2e160b537717cae869a85e1811a --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

# Replace /home/me/drafters in deployment.yaml with your local drafter directory before deploying:
keystone deploy model --file llamacpp/muse-glimmer-1.5-30b-q8-48gib/deployment.yaml --activate --wait
```

## Measured through Keystone 0.6.0

| Metric | Value |
|---|---|
| Context sweep decode (`0.5k / 2k / 8k / 16k / 30k / 60k`) | **`1,005 / 988 / 673 / 596 / 576 / 559 tok/s`** |
| Context sweep prefill (`0.5k / 2k / 8k / 16k / 30k / 60k`) | `2,855 / 3,298 / 4,030 / 4,088 / 3,995 / 3,766 tok/s` (`7.56 s` @ 30k, `16.1 s` @ 60k) |
| Workloads (`prompts-workloads.json`) `C1 / C2 / C3 / C4` aggregate | **`125 / 154 / 219 / 209 tok/s`** median (`262.1` C3 / `227.1` C4 peak; $\tau=3.47$ C1, $3.87$ C3) |
| Code Edits (`prompts-code-edits.json`) `C1` | **`607.1 tok/s`** median (`157.2–769.6` peak) |
| Peak GPU VRAM | **`33.73 GiB`** (`34,542 MiB` sampled across `bench/results.json`) |

Full `shardiolabs-bench` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/code-edits/results.json](bench/code-edits/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract & Accuracy

- **Serving contract ([`bench/contract/deployment.json`](bench/contract/deployment.json)):** `4/6` core checks pass (`thinking_on`, `tool_call`, `json_schema`, and `12k` retrieval `ORBIT-9481-COBALT` in `2.94 s` TTFT PASS; **`thinking_off` and `prefix_cache` FAIL** because the harness ran `--thinking-off-mode enable_thinking`, which does not suppress `<thought>` on Muse-Glimmer — `prefix_cache` recorded **`99.73%`** cached-token hit rate and **`7.76×`** TTFT speedup `2.09 s → 0.27 s` before hitting the 128-token turn-2 cap inside `<thought>`). **`5/9` probes PASS** (all **`5/5` coding-agent tool probes PASS**; `stop_clipping`, `prestream_error_survival`, `branched_prefix_replay`, and `long_context_coherence` fail — the last two for the same `enable_thinking` token-cap reason).
- **GSM8K-250 ([`bench/accuracy/gsm8k.json`](bench/accuracy/gsm8k.json)):** **`242/250` (`96.8%`)**, `4` truncated, `0` errors.
- **Tools-30 ([`bench/accuracy/tools.json`](bench/accuracy/tools.json)):** **`30/30` (`100.0%`)**, `0` markup leaks, `0` errors.
