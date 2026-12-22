# Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S + DFlash-2 + Chained N-Gram on llama.cpp (16 GiB All-GPU)

All-GPU `16 GiB` discrete GPU deployment of **Muse-Glimmer-1.5-30B** using **ISTA-DASLab's `GSQ-RCO-IQ3_S`** GGUF (`12.52 GiB`) paired with a GPU-resident **DFlash-2** drafter (`1.53 GiB`) and chained **`ngram-mod,draft-dflash`** speculative decoding on native `engine: llamacpp`.

By fitting all `52/52` target layers, the DFlash-2 drafter, and `2 × 32k` (`65,536` total) `Q8_0` KV cache inside **`13.44 GiB` idle VRAM** (`13,764 MiB`, zero CPU offload), this recipe runs **`3.9×` faster** than CPU-offloaded `Q4_K` on 16 GiB cards (`137.2 / 104.7 / 110.6 tok/s` across `0.5k / 8k / 30k` vs. `35.2 / 28.6 / 28.2 tok/s`), hits **`207.8 tok/s` median (`247.5` peak) at `C2`** (`7×` faster than `35.3 tok/s`), reaches **`546.0 tok/s` decode (`604.7` peak)** on code edits, and scores **`30/30` (100%) on Tools-30** and **`96/100` (96.0%) on GSM8K-100**.

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.5.3+` (native `engine: llamacpp`) |
| Engine | `llama.cpp 1.2.0-dev` (`e251ff1`, CUDA `13.2`, SM120a) |
| Checkpoint | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`, `12.52 GiB`) |
| Drafter | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` @ `d332e319c585a31e6fc90b5631b93f625c5537e7` (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, `1.53 GiB`) |
| Hardware measured | Projected `16 GiB` discrete fit (measured on 1× NVIDIA GeForce RTX 5090 `32 GB`, `13.44 GiB` / `13,764 MiB` idle VRAM) |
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

| Context | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Idle VRAM |
|---|---:|---:|---:|---:|
| `0.5k` | **137.2** | 2,560 | 0.192 | 13.44 GiB |
| `8k` | **104.7** | 4,012 | 2.010 | 13.44 GiB |
| `30k` | **110.6** | 4,096 | 7.382 | 13.44 GiB |

| Workload | Streams | Aggregate (tok/s) | Decode / stream (tok/s) | Peak Request (tok/s) | TTFT p50 |
|---|---:|---:|---:|---:|---:|
| Chat & Code (`prompts-workloads.json`) | `C1` | **186.1** *(max 190.7)* | **195.2** | `200.5` | `135 ms` |
| Chat & Code (`prompts-workloads.json`) | `C2` | **207.8** *(max 247.5)* | **144.2** | `160.8` | `199 ms` |
| Code Edits (`prompts-code-edits.json`) | `C1` | **451.3** *(max 490.7)* | **546.0** | **`604.7`** | `296 ms` |

- **Startup:** `9 s` cold start (`13,764 MiB` / `13.44 GiB` idle VRAM).
- **Accuracy:** **Tools-30 `30/30` (`100%`)**, **GSM8K-100 `96/100` (`96.0%`)**, `0` truncations, `0` errors.
- **Serving contract:** `thinking_on`, `thinking_off`, `tool_call`, `json_schema`, `12k` retrieval, and **`5/5` extended `--tool-probes` PASS**; prefix cache verified at **`99.73%`** hit rate (**`7.43×`** TTFT speedup; note `turn2_answer_has_needle: false` under default-effort 64-tok cap, matching the `Q4_K` baseline contract).
