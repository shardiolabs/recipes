# Muse-Glimmer-1.5-30B Magnitude QAD IQ3_XXS + DFlash-2 on llama.cpp (16 GiB All-GPU)

All-GPU `16 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **Magnitude's QAD `IQ3_XXS`** GGUF (`10.51 GiB`, OpenEvals Local LLM Leaderboard **#14 / 69.30 index**: `62.5` DeepSWE, `76.1` Terminal-Bench 2.1) paired with a GPU-resident **DFlash-2** drafter and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp` through published **Keystone `0.6.0`**.

At `10.51 GiB` on disk (`2.01 GiB` smaller than `GSQ-RCO-IQ3_S`), all `52/52` target layers, the DFlash-2 drafter, and **`4 × 32k` (`131,072` total) `Q8_0` KV cache** fit inside **`14.19–14.23 GiB` sampled VRAM** (`14,532–14,568 MiB`, zero CPU offload) — fitting cleanly under Keystone's default `14.72 GiB` 16 GiB managed ceiling with double the concurrency of [`muse-glimmer-1.5-30b-iq3s-16gib`](../muse-glimmer-1.5-30b-iq3s-16gib/), delivering **`168 / 183 / 246 / 241 tok/s`** median (`393.2` C4 peak) across `C1–C4`, **`856.1 tok/s` median (`931.5` peak)** on code edits, **`241/250` (`96.4%`) GSM8K-250**, and **`30/30` (`100%`) Tools-30**.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-qad-iq3xxs-16gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-qad-iq3xxs-16gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (published `keystone-0.6.0-linux-x86_64.tar.gz`, `keystone start standalone`) |
| Engine | `llama.cpp 1.2.0-dev` (`237d044`, CUDA `12.8`, SM120a) |
| Checkpoint | [`magnitudedev/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) @ `a0b873f58bfa56735dbf948ca50f84178e1c7754` (`IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf`, `10.51 GiB`, Apache 2.0) |
| Drafter | [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `1.75 GiB`, Apache 2.0) |
| Hardware measured | Projected `16 GiB` discrete fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition `96 GB`, driver `580.65.06`, Ubuntu 24.04.3; `14.19–14.23 GiB` sampled VRAM; declares `gpu: 14.5GiB, ram: 8GiB`) |
| Context & concurrency | `4 × 32,768` (`131,072` total, `Q8_0` KV cache), text-only, chained `--spec-type ngram-mod,draft-dflash` |
| Measured | `2026-12-25` |

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

# Replace /home/me/drafters in deployment.yaml with your local drafter directory before deploying:
keystone deploy model --file llamacpp/muse-glimmer-1.5-30b-qad-iq3xxs-16gib/deployment.yaml --activate --wait
```

## Measured through Keystone 0.6.0

| Metric | Value |
|---|---|
| Context sweep decode (`0.5k / 1k / 2k / 4k / 8k / 16k / 30k`) | **`1,122 / 1,118 / 1,108 / 773 / 772 / 693 / 606 tok/s`** |
| Context sweep prefill (`0.5k / 2k / 8k / 16k / 30k`) | `3,260 / 3,496 / 4,106 / 4,172 / 4,069 tok/s` (`7.43 s` TTFT @ 30k) |
| Workloads (`prompts-workloads.json`) `C1 / C2 / C3 / C4` aggregate | **`168 / 183 / 246 / 241 tok/s`** median (`376.8` C3 / `393.2` C4 peak; $\tau=3.74$ C1, $3.26$ C4) |
| Code Edits (`prompts-code-edits.json`) `C1` | **`856.1 tok/s`** median (`650.8–931.5` peak) |
| Peak GPU VRAM | **`14.23 GiB`** (`14.19–14.23 GiB` sampled across `bench/results.json`) |

Full `shardiolabs-bench` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/code-edits/results.json](bench/code-edits/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract & Accuracy

- **Serving contract ([`bench/contract/deployment.json`](bench/contract/deployment.json)):** `4/6` core checks pass (`thinking_on`, `tool_call`, `json_schema`, and `12k` retrieval `ORBIT-9481-COBALT` in `2.94 s` TTFT PASS; **`thinking_off` and `prefix_cache` FAIL** because the harness ran `--thinking-off-mode enable_thinking`, which does not suppress `<thought>` on Muse-Glimmer — `prefix_cache` recorded **`99.73%`** cached-token hit rate and **`9.08×`** TTFT speedup `2.09 s → 0.23 s` before hitting the 128-token turn-2 cap inside `<thought>`). **`5/9` probes PASS** (all **`5/5` coding-agent tool probes PASS**; `stop_clipping`, `prestream_error_survival`, `branched_prefix_replay`, and `long_context_coherence` fail — the last two for the same `enable_thinking` token-cap reason).
- **GSM8K-250 ([`bench/accuracy/gsm8k.json`](bench/accuracy/gsm8k.json)):** **`241/250` (`96.4%`)**, `3` truncated, `0` errors.
- **Tools-30 ([`bench/accuracy/tools.json`](bench/accuracy/tools.json)):** **`30/30` (`100.0%`)**, `0` markup leaks, `0` errors.
