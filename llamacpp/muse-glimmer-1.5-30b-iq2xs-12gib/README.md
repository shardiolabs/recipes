# Muse-Glimmer-1.5-30B GSQ-RCO IQ2_XS + DFlash-2 + Chained N-Gram on llama.cpp (12 GiB All-GPU)

All-GPU `12 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **ISTA-DASLab's `GSQ-RCO-IQ2_XS`** GGUF (`10.23 GiB`) paired with a GPU-resident **DFlash-2** drafter (`1.53 GiB`) and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp`.

By fitting all `52/52` target layers, the DFlash-2 drafter, and `1 × 32k` `Q8_0` KV cache inside **`10.84 GiB` idle VRAM** (`11,100 MiB`, zero CPU offload), this recipe runs **`7.3×–7.9×` faster** than CPU-offloaded `Q4_K` on 12 GiB cards (`112.9 / 96.5 / 114.1 tok/s` across `0.5k / 8k / 30k` vs. `15.5 / 13.2 / 14.4 tok/s`), reaches **`427.2 tok/s` median decode (`457.9` peak)** on code edits, and scores **`30/30` (100%) on Tools-30** and **`96/100` (96.0%) on GSM8K-100**.

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.3+` (native `engine: llamacpp`) |
| Engine | `llama.cpp 1.2.0-dev` (`e251ff1`, CUDA `13.2`, SM120a) |
| Checkpoint | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`, `10.23 GiB`) |
| Drafter | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, `1.53 GiB`) |
| Hardware measured | Projected `12 GiB` discrete fit (measured on 1× NVIDIA GeForce RTX 5090 `32 GB`, `10.84 GiB` / `11,100 MiB` idle VRAM) |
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

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Idle VRAM |
|---|---:|---:|---:|---:|
| `0.5k` | **112.9** | 2,532 | 0.194 | 10.84 GiB |
| `8k` | **96.5** | 3,938 | 2.047 | 10.84 GiB |
| `30k` | **114.1** | 4,097 | 7.380 | 10.84 GiB |

| Workload (`C1`) | Aggregate (tok/s) | Decode (tok/s) | Peak Request (tok/s) | TTFT p50 |
|---|---:|---:|---:|---:|
| Chat & Code (`prompts-workloads.json`) | **137.0–141.4** | **141.8–146.6** | `168.2` | `132 ms` |
| Code Edits (`prompts-code-edits.json`) | **371.2** *(max 394.0)* | **427.2** | **`457.9`** | `297 ms` |

- **Startup:** `8 s` cold start (`11,100 MiB` / `10.84 GiB` idle VRAM).
- **Accuracy:** **Tools-30 `30/30` (`100%`)**, **GSM8K-100 `96/100` (`96.0%`)**, `0` truncations, `0` errors.
- **Serving contract:** `thinking_on`, `thinking_off`, `tool_call`, `json_schema`, `12k` retrieval, and **`5/5` extended `--tool-probes` PASS**; prefix cache verified at **`99.73%`** hit rate (**`7.02×`** TTFT speedup; note `turn2_answer_has_needle: false` under default-effort 64-tok cap, matching the `Q4_K` baseline contract).
