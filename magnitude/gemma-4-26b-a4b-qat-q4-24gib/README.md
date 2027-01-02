# Gemma-4-26B-A4B QAT Q4_0 on Native Magnitude (24 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) at pinned revision `d1c082be9cf3c8a514acf63b8761f4b41935842e` (`gemma-4-26B_q4_0-it.gguf`, `13.45 GiB` source file per [`bench/keystone-startup.json`](bench/keystone-startup.json)) (native-only; no external Shardio KV integration).

> Part of the [Wave 2 5-Engine + Shardio KV comparison](../../comparisons/wave2-5engines-shardiokv-rtxpro6000/). Fastest decode of the four evaluated engines that ran on `Gemma-4-26B-A4B` (TensorFold unsupported): **`258.7–261.4 tok/s`** (`260.17` mean across `213–464`-token completions, **`7/7` passkey**) in **`17,282 MiB`** (`16.88 GiB`) post-workload VRAM — `1.59×` mean over vLLM NVFP4 (`163.94 tok/s`), `1.78×` over SGLang NVFP4 (`146.22 tok/s`), and `1.35×` over llama.cpp steady mean (`192.49 tok/s`) / `1.32×` over peak (`197.7 tok/s`).

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/gemma-4-26b-a4b-qat-q4-24gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

> **Sizing note:** The live measurement in [`bench/keystone-startup.json`](bench/keystone-startup.json) reserved `24 GiB` (`25,769,803,776` bytes) of GPU memory on the 96 GiB test host while post-workload VRAM peaked at `17,282 MiB` (`16.88 GiB`). The shipped `deployment.yaml` lowers `resources.gpu` to `20GiB` so the deployment clears Keystone's 5% discrete reserve on `24 GiB` cards (`20 GiB` reservation unmeasured separately).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-02)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `15,626–16,085` prompt tokens, `213–464`-token completions, `context_length: 20480`). Raw receipts: [`magnitude-native.json`](bench/magnitude-native.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** |
| **Cold prefill TTFT (avg)** | `1.3696 s` |
| **T4 / T5 return TTFT (uncached)** | `1.4064 s` / `1.3607 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `1.3651 s` (`0` cached) |
| **Decode throughput (`213–464`-tok completions)** | **`258.7–261.4 tok/s`** (`260.17` mean) |
| **GPU VRAM (idle → post-workload)** | `16,336 MiB` → **`17,282 MiB`** (`16.88 GiB`) |
