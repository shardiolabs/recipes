# Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S + DFlash-2 + Chained N-Gram on llama.cpp (16 GiB All-GPU)

All-GPU `16 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **ISTA-DASLab's `GSQ-RCO-IQ3_S`** GGUF (`12.52 GiB`) paired with a GPU-resident **DFlash-2** drafter (`1.53 GiB`) and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp`.

By fitting all `52/52` target layers, the DFlash-2 drafter, and `2 × 32k` (`65,536` total) `Q8_0` KV cache inside **`13.44 GiB` idle / `13.95 GiB` peak VRAM** (`13,764 / 14,280 MiB`, zero CPU offload — fitting comfortably inside Keystone's default `14.72 GiB` managed budget on 16 GiB cards), this recipe runs **`3.7×–3.9×` faster** than CPU-offloaded `Q4_K` on 16 GiB cards (`137.2 / 104.7 / 110.6 tok/s` across `0.5k / 8k / 30k` vs. `35.2 / 28.6 / 28.2 tok/s`), hits **`207.8 tok/s` median (`247.5` peak round) at `C2`** (`5.9×` higher median than `35.3 tok/s`, noting the `Q4_K` baseline used `prompts.json` at `256` tokens while this run used `prompts-workloads.json` at `512` tokens), reaches **`546.0 tok/s` decode (`604.7` peak)** on code edits, and scores **`30/30` (100%) on Tools-30** and **`96/100` (96.0%) on GSM8K-100**.

> [!NOTE]
> **Memory footprint:** While the `12.52 GiB` target GGUF + `1.53 GiB` drafter GGUF total `14.05 GiB` on disk, measured idle VRAM is `13.44 GiB` (expected because `llama.cpp`'s `draft-dflash` shares the target's token embedding / LM-head weights rather than duplicating them on GPU; not separately broken out in the server log).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/llamacpp-muse-glimmer-1.5-30b-iq3s-16gib`) marked `outside_keystone`: deployment.yaml references a host-local drafter, template, or asset path that must be configured on the target host; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle show shardio-llamacpp/shardio/llamacpp-muse-glimmer-1.5-30b-iq3s-16gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.3+` (native `engine: llamacpp`) |
| Engine | `llama.cpp 1.2.0-dev` (`e251ff1`, CUDA `13.2`, SM120a) |
| Checkpoint | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`, `12.52 GiB`) |
| Drafter | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, `1.53 GiB`) |
| Hardware measured | Projected `16 GiB` discrete fit (measured on 1× NVIDIA GeForce RTX 5090 `32 GB`, `13.44 GiB` idle / `13.95 GiB` peak VRAM) |
| Context & concurrency | `2 × 32,768` (`65,536` total `Q8_0` KV cache), text-only, chained `--spec-type ngram-mod,draft-dflash` (`k=15` DFlash-2, `12`-tok match / `16–64`-tok draft `ngram-mod`) |
| Measured | `2026-12-22` |

## Quickstart

```bash
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --revision d332e319c585a31e6fc90b5631b93f625c5537e7 --local-dir /home/me/drafters

keystone engine add /path/to/llama-server --name llamacpp \
  --approve-option=--spec-draft-model --approve-path /home/me/drafters

keystone deploy model \
  --file llamacpp/muse-glimmer-1.5-30b-iq3s-16gib/deployment.yaml --activate --wait
```

## Measured Performance & Accuracy

Measured with `shardiolabs-bench` (`temperature=0.0`, `reasoning_effort=low`, `2` runs per context point, `128` output tokens; `C1–C2` balanced workloads `prompts-workloads.json`, `512` tok; `C1` code edits `prompts-code-edits.json`, `1024` tok). Raw artifacts live in [`bench/`](bench/).

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Idle / Peak VRAM |
|---|---:|---:|---:|---:|
| `0.5k` | **137.2** | 2,560 | 0.192 | 13.44 / 13.95 GiB |
| `8k` | **104.7** | 4,012 | 2.010 | 13.44 / 13.95 GiB |
| `30k` | **110.6** | 4,096 | 7.382 | 13.44 / 13.95 GiB |

| Workload | Streams | Aggregate (tok/s) | Decode / stream (tok/s) | Peak Request (tok/s) | TTFT p50 |
|---|---:|---:|---:|---:|---:|
| Mixed Workloads (`prompts-workloads.json`, 2 code prompts) | `C1` | **186.1** *(max 190.7)* | **195.2** | `200.5` | `135 ms` |
| Mixed Workloads (`prompts-workloads.json`, 3 math + 1 prose) | `C2` | **207.8** *(max 247.5)* | **144.2** | `160.8` | `199 ms` |
| Code Edits (`prompts-code-edits.json`, 2 recorded prompts, spread `487–605`) | `C1` | **451.3** *(max 490.7)* | **546.0** | **`604.7`** | `296 ms` |

- **Startup:** `~9 s` cold start (`13.44 GiB` idle / `13.95 GiB` peak VRAM).
- **Accuracy:** **Tools-30 `30/30` (`100%`)**, **GSM8K-100 `96/100` (`96.0%`)**, `0` truncations, `0` errors.
- **Serving contract ([`bench/contract.json`](bench/contract.json)):** **`5/6` core PASS** (`contract_pass: false` — `thinking_on`, `thinking_off`, `tool_call`, `json_schema`, and `12k` retrieval PASS; `prefix_cache` failed `turn2_answer_has_needle: false` under the verifier's 128-token turn-2 cap despite a **`99.73%`** cached-token hit rate and **`7.43×`** TTFT speedup) and **`5/7` probes PASS** (all 5 tool-calling probes PASS; `stop_clipping` failed with empty reference content and `prestream_error_survival` failed because `llama-server` accepted the negative-control temperature with HTTP 200).
