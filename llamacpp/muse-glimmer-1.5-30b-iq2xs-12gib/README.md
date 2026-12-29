# Muse-Glimmer-1.5-30B GSQ-RCO IQ2_XS + DFlash-2 + Chained N-Gram on llama.cpp (12 GiB All-GPU)

All-GPU `12 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **ISTA-DASLab's `GSQ-RCO-IQ2_XS`** GGUF (`10.23 GiB`) paired with a GPU-resident **DFlash-2** drafter (`1.53 GiB`) and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp`.

By fitting all `52/52` target layers, the DFlash-2 drafter, and `1 × 32k` `Q8_0` KV cache inside **`10.84 GiB` idle / `11.34 GiB` peak VRAM** (`11,100 / 11,614 MiB`, zero CPU offload), this recipe runs **`7.3×–7.9×` faster** than CPU-offloaded `Q4_K` on 12 GiB cards (`112.9 / 96.5 / 114.1 tok/s` across `0.5k / 8k / 30k` vs. `15.5 / 13.2 / 14.4 tok/s`), reaches **`427.2 tok/s` median decode (`457.9` peak)** on code edits, and scores **`30/30` (100%) on Tools-30** and **`96/100` (96.0%) on GSM8K-100**.

> [!NOTE]
> **12 GiB VRAM headroom & memory footprint:** Measured peak VRAM is **`11.34 GiB`**, which fits a physical 12 GiB GPU (`~11.99 GiB`) but exceeds Keystone's default `8%` `free_reserve` (`11.04 GiB`). On a 12 GiB host, lower host `free_reserve` to `5%` (`11.40 GiB` managed) so `resources.gpu: 11648MiB` (`11.375 GiB`) is admitted. Note also that while the `10.23 GiB` target GGUF + `1.53 GiB` drafter GGUF total `11.76 GiB` on disk, measured idle VRAM is `10.84 GiB` (expected because `llama.cpp`'s `draft-dflash` shares the target's token embedding / LM-head weights rather than duplicating them on GPU; not separately broken out in the server log).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-iq2xs-12gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-iq2xs-12gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.3+` (native `engine: llamacpp`) |
| Engine | `llama.cpp 1.2.0-dev` (`e251ff1`, CUDA `13.2`, SM120a) |
| Checkpoint | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`, `10.23 GiB`) |
| Drafter | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, `1.53 GiB`) |
| Hardware measured | Projected `12 GiB` discrete fit (measured on 1× NVIDIA GeForce RTX 5090 `32 GB`, `10.84 GiB` idle / `11.34 GiB` peak VRAM) |
| Context & concurrency | `1 × 32,768` (`Q8_0` KV cache), text-only, chained `--spec-type ngram-mod,draft-dflash` (`k=15` DFlash-2, `12`-tok match / `16–64`-tok draft `ngram-mod`) |
| Measured | `2026-12-22` |

## Quickstart

```bash
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --revision d332e319c585a31e6fc90b5631b93f625c5537e7 --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

keystone deploy model \
  --file llamacpp/muse-glimmer-1.5-30b-iq2xs-12gib/deployment.yaml --activate --wait
```

## Measured Performance & Accuracy

Measured with `shardiolabs-bench` (`temperature=0.0`, `reasoning_effort=low`, `2` runs per context point, `128` output tokens; `C1` balanced workloads `prompts-workloads.json`, `512` tok; `C1` code edits `prompts-code-edits.json`, `1024` tok). Raw artifacts live in [`bench/`](bench/).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Idle / Peak VRAM |
|---|---:|---:|---:|---:|
| `0.5k` | **112.9** | 2,532 | 0.194 | 10.84 / 11.34 GiB |
| `8k` | **96.5** | 3,938 | 2.047 | 10.84 / 11.34 GiB |
| `30k` | **114.1** | 4,097 | 7.380 | 10.84 / 11.34 GiB |

| Workload (`C1`) | Aggregate (tok/s) | Decode (tok/s) | Peak Request (tok/s) | TTFT p50 |
|---|---:|---:|---:|---:|
| Mixed Workloads (`prompts-workloads.json`, 2 prompts: code & math) | **137.0–141.4** | **141.8–146.6** | `168.2` | `132 ms` |
| Code Edits (`prompts-code-edits.json`, 2 recorded prompts, spread `397–458`) | **371.2** *(max 394.0)* | **427.2** | **`457.9`** | `297 ms` |

- **Startup:** `~8 s` cold start (`10.84 GiB` idle / `11.34 GiB` peak VRAM).
- **Accuracy:** **Tools-30 `30/30` (`100%`)**, **GSM8K-100 `96/100` (`96.0%`)**, `0` truncations, `0` errors.
- **Serving contract ([`bench/contract.json`](bench/contract.json)):** **`5/6` core PASS** (`contract_pass: false` — `thinking_on`, `thinking_off`, `tool_call`, `json_schema`, and `12k` retrieval PASS; `prefix_cache` failed `turn2_answer_has_needle: false` under the verifier's 128-token turn-2 cap despite a **`99.73%`** cached-token hit rate and **`7.02×`** TTFT speedup) and **`5/7` probes PASS** (all 5 tool-calling probes PASS; `stop_clipping` failed with empty reference content and `prestream_error_survival` failed because `llama-server` accepted the negative-control temperature with HTTP 200).
