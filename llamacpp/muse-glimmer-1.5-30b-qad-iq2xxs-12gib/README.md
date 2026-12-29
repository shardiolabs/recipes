# Muse-Glimmer-1.5-30B Magnitude QAD IQ2_XXS + DFlash-2 on llama.cpp (12 GiB All-GPU)

All-GPU `12 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **Magnitude's QAD `IQ2_XXS`** GGUF (`8.03 GiB`, OpenEvals Local LLM Leaderboard **#21 / 62.75 index**: `56.2` DeepSWE, `69.3` Terminal-Bench 2.1) paired with a GPU-resident **DFlash-2** drafter and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp` through published **Keystone `0.6.0`**.

Because the `8.03 GiB` QAD `IQ2_XXS` checkpoint is `2.20 GiB` lighter than `GSQ-RCO-IQ2_XS` (`10.23 GiB`), all `52/52` target layers, the DFlash-2 drafter, and **`2 × 32k` (`65,536` total) `Q8_0` KV cache** fit inside **`11.08–11.12 GiB` sampled VRAM** (`11,350–11,388 MiB`, zero CPU layer offload) — doubling concurrency over [`muse-glimmer-1.5-30b-iq2xs-12gib`](../muse-glimmer-1.5-30b-iq2xs-12gib/) in `0.22 GiB` less VRAM, delivering **`175 tok/s` C1 / `213 tok/s` C2 aggregate** on diverse workloads (`874.7 tok/s` median / `977.8` peak on code edits), **`241/250` (`96.4%`) GSM8K-250**, and **`30/30` (`100%`) Tools-30**.

> [!NOTE]
> **12 GiB Keystone reserve note:** Measured peak VRAM at `2 × 32k` is **`11.12 GiB`**, which is `80 MiB` above Keystone's default `8%` GPU `free_reserve` (`11.04 GiB` / `11,305 MiB`) on a physical 12 GiB card. On a 12 GiB host, either lower host `free_reserve` to `5%` (`11.40 GiB` managed) so `resources.gpu: 11520MiB` keeps `2 × 32k` concurrency, or set `max_concurrent_requests: 1` and lower `resources.gpu` to `11008MiB` (projected `~10.8 GiB` at `1 × 32k` under the default `8%` reserve; unmeasured).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-qad-iq2xxs-12gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-qad-iq2xxs-12gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (published `keystone-0.6.0-linux-x86_64.tar.gz`, `keystone start standalone`) |
| Engine | `llama.cpp 1.2.0-dev` (`237d044`, CUDA `12.8`, SM120a) |
| Checkpoint | [`magnitudedev/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) @ `a0b873f58bfa56735dbf948ca50f84178e1c7754` (`IQ2_XXS/Muse-Glimmer-1.5-30B-IQ2_XXS.gguf`, `8.03 GiB`, Apache 2.0) |
| Drafter | [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) @ `916bf4e6737f6e99751310a7d4c569f21da516aa` (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `1.75 GiB`, Apache 2.0) |
| Hardware measured | Projected `12 GiB` discrete fit (measured on 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition `96 GB`, driver `580.65.06`, Ubuntu 24.04.3; `11.08–11.12 GiB` sampled VRAM; declares `gpu: 11520MiB, ram: 8GiB`) |
| Context & concurrency | `2 × 32,768` (`65,536` total, `Q8_0` KV cache), text-only, chained `--spec-type ngram-mod,draft-dflash` |
| Measured | `2026-12-25` |

## Quickstart

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

# Replace /home/me/drafters in deployment.yaml with your local drafter directory before deploying:
keystone deploy model --file llamacpp/muse-glimmer-1.5-30b-qad-iq2xxs-12gib/deployment.yaml --activate --wait
```

## Measured through Keystone 0.6.0

| Metric | Value |
|---|---|
| Context sweep decode (`0.5k / 1k / 2k / 4k / 8k / 16k / 30k`) | **`1,208 / 1,193 / 1,185 / 858 / 839 / 847 / 741 tok/s`** |
| Context sweep prefill (`0.5k / 2k / 8k / 16k / 30k`) | `3,491 / 3,863 / 4,334 / 4,367 / 4,281 tok/s` (`7.06 s` TTFT @ 30k) |
| Workloads (`prompts-workloads.json`) `C1 / C2` aggregate | **`175`** (`167–224`, `179`/stream, $\tau=3.46$) / **`213 tok/s`** (`198–249`, `117`/stream, $\tau=3.04$) |
| Code Edits (`prompts-code-edits.json`) `C1` | **`874.7 tok/s`** median (`198.7–977.8` peak) |
| Peak GPU VRAM | **`11.12 GiB`** (`11.08–11.12 GiB` sampled across `bench/results.json`) |

Full `shardiolabs-bench` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json) · [bench/code-edits/results.json](bench/code-edits/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract & Accuracy

- **Serving contract ([`bench/contract/deployment.json`](bench/contract/deployment.json)):** `4/6` core checks pass (`thinking_on`, `tool_call`, `json_schema`, and `12k` retrieval `ORBIT-9481-COBALT` in `2.82 s` TTFT PASS; **`thinking_off` and `prefix_cache` FAIL** because the harness ran `--thinking-off-mode enable_thinking`, which does not suppress `<thought>` on Muse-Glimmer — `thinking_off` answered `399` inside `<thought>`, and `prefix_cache` recorded **`99.73%`** cached-token hit rate and **`6.82×`** TTFT speedup `2.00 s → 0.29 s` before hitting the 128-token turn-2 cap inside `<thought>`). **`5/9` probes PASS** (all **`5/5` coding-agent tool probes PASS**: `tool_string_json_preservation`, `tool_stream_parallel`, `tool_zero_arg`, `tool_multiturn_roundtrip`, `tool_choice_none`; `stop_clipping`, `prestream_error_survival`, `branched_prefix_replay`, and `long_context_coherence` fail — the last two for the same `enable_thinking` token-cap reason).
- **GSM8K-250 ([`bench/accuracy/gsm8k.json`](bench/accuracy/gsm8k.json)):** **`241/250` (`96.4%`)**, `3` truncated, `0` errors.
- **Tools-30 ([`bench/accuracy/tools.json`](bench/accuracy/tools.json)):** **`30/30` (`100.0%`)**, `0` markup leaks, `0` errors.
